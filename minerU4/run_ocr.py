#!/usr/bin/env python3
"""MinerU 4.0 本地 Colab CLI 调度脚本。

功能:
1. 自动复用已有 Colab 会话；若会话不存在则新建 GPU 运行时（默认 L4）、挂载 Google Drive，
   并按需自动执行 Cell1.py（安装 MinerU 4.0）与 Cell2.py（原子拷贝模型到本地高速盘）。
2. 支持命令行传入一个或多个 Google Drive 内的 PDF 文件路径或目录路径（给定目录时自动扫描该当前目录下的所有 PDF，
   不递归子目录，并逐个串行 OCR），也支持无参数交互式输入与云盘列表浏览。
3. 自动为每个 PDF 在 Google Drive 分配独立的中间批次 ZIP 目录（支持断线重连与断点续传）与合并目录，
   依次执行 Cell3.py（分批 OCR）与 Cell4.py（按页码数值顺序合并为 full_book.md + images/）。
4. 在 Colab 本地高速盘将合并结果打包为单个 ZIP，经 colab download 高速拉取到本地后自动校验并安全解压。
5. 默认保持会话以便连续处理后续文件；传入 --stop 可在完成后自动释放 GPU 资源。
6. 全链路透明日志：自动在 log/ 目录下按命名规则落盘完整运行日志（含环境元数据、每条 colab 命令与耗时、
   远程标准输出/错误、JSON 状态快照、异常堆栈与最终汇总），并维护 log/latest.log 软链，便于回溯或交给 AI 排障。

示例:
    # 交互式输入 PDF 文件名或云盘目录
    python3 run_ocr.py

    # 直接指定 Google Drive 根目录下的 PDF 文件名
    python3 run_ocr.py 预代数_5_8.pdf

    # 指定 Google Drive 目录（仅扫描该当前目录下所有 PDF 并逐个 OCR）
    python3 run_ocr.py books/
    python3 run_ocr.py /content/drive/MyDrive/books --stop

    # 指定多个 PDF 或目录混合处理，完成后自动关闭会话
    python3 run_ocr.py books/math.pdf /content/drive/MyDrive/physics_dir --stop

    # 浏览 Google Drive 中的 PDF 文件
    python3 run_ocr.py --list-drive

    # 仅关闭当前会话释放 GPU
    python3 run_ocr.py --stop
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, TextIO

SCRIPT_DIR = Path(__file__).resolve().parent
CELL1_PATH = SCRIPT_DIR / "Cell1.py"
CELL2_PATH = SCRIPT_DIR / "Cell2.py"
CELL3_PATH = SCRIPT_DIR / "Cell3.py"
CELL4_PATH = SCRIPT_DIR / "Cell4.py"

DEFAULT_SESSION = "mineru"
DEFAULT_GPU = "L4"
DEFAULT_GPU_RETRIES = 3
DEFAULT_GPU_RETRY_DELAY = 10.0
DEFAULT_EXEC_RETRIES = 3
DEFAULT_EXEC_RETRY_DELAY = 5.0
DEFAULT_HANG_GRACE_SECONDS = 5.0
DEFAULT_DRIVE_MOUNT = "/content/drive"

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
IPYTHON_TRACEBACK_RE = re.compile(
    r"-{20,}\s*([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Exit|Interrupt|Warning)?)\s+Traceback \(most recent call last\)"
)
WORKER_PREFIX_RE = re.compile(r"^\([A-Za-z0-9_.-]+\s+pid=\d+\) ?")
NOISY_REMOTE_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # transformers 配置与弃用刷屏（兼容被截断左括号的 `transformers]` 形式）
    re.compile(r"^\[?transformers\]\s+", re.IGNORECASE),
    # vLLM 常规 INFO / 非致命 WARNING（保留 ERROR / CRITICAL）
    re.compile(r"^(?:INFO|WARNING)\s+\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+\[[^\]]+\]"),
    # torch._inductor / distributed rank 级 INFO / WARNING（保留 E/F）
    re.compile(r"^\[rank\d+\]:[IW]\d{4}\s+\d{2}:\d{2}:\d{2}"),
    # HuggingFace Hub 未设置 HF_TOKEN 的重复告警
    re.compile(r"^(?:Warning:\s+You are sending unauthenticated requests to the HF Hub|WARNING:huggingface_hub\.)"),
)
PYTHON_WARNING_LINE_RE = re.compile(
    r"^.+:\d+:\s*(?:UserWarning|DeprecationWarning|FutureWarning|PendingDeprecationWarning):\s+"
)


class RemoteNoiseFilter:
    """过滤云端推理框架（vLLM / transformers / pandas 等）的冗长 INFO 与无害 Warning。

    仅过滤明确的噪声行，绝不吞掉 ERROR/CRITICAL/Traceback/MinerU 主进度与心跳日志。
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.suppressed_count = 0
        self._expect_warning_context = False

    def should_suppress(self, raw_line: str) -> bool:
        if not self.enabled:
            return False

        clean = ANSI_ESCAPE_RE.sub("", raw_line).rstrip("\r\n")
        prefix_match = WORKER_PREFIX_RE.match(clean)
        body = clean[prefix_match.end() :] if prefix_match else clean
        stripped = body.strip()

        if self._expect_warning_context:
            self._expect_warning_context = False
            # Python warnings 输出源码上下文行通常以 2+ 空格缩进（如 `  from pandas.core import (`）
            if body.startswith("  ") and stripped:
                self.suppressed_count += 1
                return True

        # 仅有 `(EngineCore pid=...)` 前缀的空行
        if prefix_match and not stripped:
            self.suppressed_count += 1
            return True

        if PYTHON_WARNING_LINE_RE.match(stripped):
            self._expect_warning_context = True
            self.suppressed_count += 1
            return True

        for pat in NOISY_REMOTE_LINE_PATTERNS:
            if pat.match(stripped):
                self.suppressed_count += 1
                return True

        return False

DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive"
DEFAULT_DRIVE_WORK_ROOT = "/content/drive/MyDrive/mineru_ocr_jobs"
DEFAULT_DRIVE_MODELS_DIR = "/content/drive/MyDrive/mineru_home/models"
DEFAULT_LOCAL_MODELS_DIR = "/content/mineru_models"
DEFAULT_ENV_STATE_FILE = "/content/mineru_env.json"
DEFAULT_LOCAL_OUT = Path("./ocr_outputs")
DEFAULT_LOG_DIR = SCRIPT_DIR / "log"

# Google Colab CLI (`google-colab-cli`) 官方支持的 GPU 列表及说明
COLAB_SUPPORTED_GPUS: list[tuple[str, str]] = [
    ("T4", "NVIDIA Tesla T4 (15 GB, 算力消耗低、通常最容易抢到)"),
    ("L4", "NVIDIA L4 (22.5 GB, 性能与性价比均衡，默认)"),
    ("A100", "NVIDIA A100 (40/80 GB, 高速推理，算力消耗较高)"),
    ("H100", "NVIDIA H100 (80 GB, 旗舰算力，库存较稀缺)"),
    ("G4", "NVIDIA G4 (RTX PRO / Blackwell 架构)"),
]

PROBE_MARKER = "__MINERU_PROBE__:"
DRIVE_CHECK_MARKER = "__MINERU_DRIVE_CHECK__:"
CHECK_PDF_MARKER = "__MINERU_PDF_CHECK__:"
LIST_PDF_MARKER = "__MINERU_PDF_LIST__:"
BUNDLE_MARKER = "__MINERU_BUNDLE__:"


class PipelineError(RuntimeError):
    """Pipeline 运行错误（用于向用户输出简洁清晰的失败原因）。"""


@dataclass
class OcrJob:
    raw_input: str
    remote_pdf_path: str
    job_name: str
    remote_zip_dir: str
    remote_merged_dir: str
    remote_bundle_zip: str
    local_extract_dir: Path
    local_bundle_zip: Path


def format_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def format_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def sanitize_job_name(name: str) -> str:
    """将文件名清洗为安全、跨平台、保留中文的目录/任务名。"""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name.strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned or "document"


def sanitize_log_token(token: str, max_len: int = 48) -> str:
    """将日志文件名片段清洗为无空格、跨平台安全且紧凑的标识。"""
    cleaned = sanitize_job_name(token).replace(" ", "_")
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("_")
    return cleaned or "run"


def build_log_tag(
    raw_inputs: list[str],
    *,
    custom_name: str | None = None,
    stop_only: bool = False,
    list_drive: bool = False,
) -> str:
    """按统一命名规则生成日志任务标签。"""
    if stop_only:
        return "stop"
    if list_drive:
        return "list_drive"
    if not raw_inputs:
        return "interactive"
    if custom_name:
        return sanitize_log_token(custom_name)
    first_raw = raw_inputs[0].strip().strip('"').strip("'")
    first_stem = PurePosixPath(first_raw).stem or first_raw
    first_token = sanitize_log_token(first_stem, max_len=40)
    if len(raw_inputs) == 1:
        return first_token
    return f"{first_token}_etc{len(raw_inputs)}"


class RunLogger:
    """全链路结构化日志记录器（控制台保持清爽，文件落盘完整时间戳、命令、远程输出与 JSON 快照）。

    日志文件命名规则:
        <YYYYMMDD_HHMMSS>_<session>_<target>[_dryrun].log
    默认输出至 `<脚本目录>/log/`（不存在自动创建），并同步更新 `log/latest.log` 软链。
    """

    def __init__(
        self,
        log_dir: Path,
        session: str,
        tag: str,
        *,
        dry_run: bool = False,
        enabled: bool = True,
    ) -> None:
        self.log_dir = log_dir.resolve()
        self.session_token = sanitize_log_token(session, max_len=24)
        self.tag_token = sanitize_log_token(tag, max_len=48)
        self.dry_run = dry_run
        self.enabled = enabled
        self.started_dt = datetime.datetime.now().astimezone()
        self.ts_prefix = self.started_dt.strftime("%Y%m%d_%H%M%S")
        self.log_path: Path | None = None
        self._fp: TextIO | None = None
        self._lock = threading.Lock()

        if self.enabled:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.log_path = self._allocate_path(self.tag_token)
            self._open_file(self.log_path)
            self._update_latest_symlink()
            self._write_raw("=" * 80 + "\n")
            self._write_raw("MINERU 4.0 OCR PIPELINE RUN LOG\n")
            self._write_raw("=" * 80 + "\n")

    def _build_filename(self, tag_token: str, suffix: str = "") -> str:
        dry_part = "_dryrun" if self.dry_run else ""
        return f"{self.ts_prefix}_{self.session_token}_{tag_token}{dry_part}{suffix}.log"

    def _allocate_path(self, tag_token: str) -> Path:
        candidate = self.log_dir / self._build_filename(tag_token)
        if not candidate.exists():
            return candidate
        pid_candidate = self.log_dir / self._build_filename(tag_token, f"_p{os.getpid()}")
        if not pid_candidate.exists():
            return pid_candidate
        idx = 2
        while True:
            numbered = self.log_dir / self._build_filename(tag_token, f"_p{os.getpid()}_{idx}")
            if not numbered.exists():
                return numbered
            idx += 1

    def _open_file(self, path: Path) -> None:
        self._fp = path.open("a", encoding="utf-8", buffering=1)

    def _update_latest_symlink(self) -> None:
        if not self.enabled or self.log_path is None:
            return
        latest = self.log_dir / "latest.log"
        try:
            if latest.is_symlink() or latest.exists():
                latest.unlink()
            latest.symlink_to(self.log_path.name)
        except OSError:
            pass

    def rename_tag(self, new_tag: str) -> None:
        """在交互模式确定目标 PDF 后，按最终任务名重命名日志文件。"""
        if not self.enabled or self.log_path is None:
            return
        new_token = sanitize_log_token(new_tag, max_len=48)
        if new_token == self.tag_token:
            return
        old_path = self.log_path
        new_path = self._allocate_path(new_token)
        self.debug("LOG", f"重命名日志文件: {old_path.name} -> {new_path.name}")
        with self._lock:
            if self._fp is not None:
                self._fp.flush()
                self._fp.close()
                self._fp = None
            try:
                old_path.rename(new_path)
                self.tag_token = new_token
                self.log_path = new_path
            except OSError:
                self.log_path = old_path
            self._open_file(self.log_path)
            self._update_latest_symlink()

    def _now_str(self) -> str:
        now = datetime.datetime.now()
        return now.strftime("%Y-%m-%d %H:%M:%S.") + f"{now.microsecond // 1000:03d}"

    def _write_raw(self, text: str) -> None:
        with self._lock:
            if self._fp is not None:
                self._fp.write(text)
                self._fp.flush()

    def log(
        self,
        level: str,
        stage: str,
        message: str,
        *,
        console: bool = False,
        stream: TextIO = sys.stdout,
    ) -> None:
        if self.enabled and self._fp is not None:
            ts = self._now_str()
            lines = message.splitlines() or [""]
            buf = "".join(f"{ts} [{level:<5}] [{stage}] {line}\n" for line in lines)
            self._write_raw(buf)
        if console:
            print(message, file=stream, flush=True)

    def info(self, stage: str, message: str, *, console: bool = True) -> None:
        self.log("INFO", stage, message, console=console, stream=sys.stdout)

    def warn(self, stage: str, message: str, *, console: bool = True) -> None:
        self.log("WARN", stage, message, console=console, stream=sys.stdout)

    def error(self, stage: str, message: str, *, console: bool = True) -> None:
        self.log("ERROR", stage, message, console=console, stream=sys.stderr)

    def debug(self, stage: str, message: str) -> None:
        self.log("DEBUG", stage, message, console=False)

    def remote_line(self, stage: str, line: str) -> None:
        text = line.rstrip("\r\n")
        self.log("INFO", f"{stage}:REMOTE", text, console=False)

    def json_block(self, level: str, stage: str, label: str, data: Any) -> None:
        if not self.enabled or self._fp is None:
            return
        pretty = json.dumps(data, indent=2, ensure_ascii=False, default=str)
        self.log(level, stage, f"{label}:\n{pretty}", console=False)

    def exception(self, stage: str, exc: BaseException) -> None:
        tb = traceback.format_exc()
        self.log("ERROR", stage, f"异常 {type(exc).__name__}: {exc}\n{tb.rstrip()}", console=False)

    def close(self) -> None:
        with self._lock:
            if self._fp is not None:
                self._fp.flush()
                self._fp.close()
                self._fp = None


def natural_sort_key(name: str) -> tuple[list[int | str], str]:
    """自然排序键：确保如 革命2.pdf 排在 革命10.pdf 之前，同时避免 int/str 混比。"""
    parts: list[int | str] = [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", name)
    ]
    return parts, name


def resolve_drive_pdf_path(raw_input: str, drive_mount: str, drive_root: str) -> str:
    """将用户输入的相对文件名/目录名或云盘路径规范化为 Colab 内的绝对路径。"""
    text = raw_input.strip().strip('"').strip("'")
    if not text:
        raise PipelineError("输入的 PDF 或目录路径为空。")

    mount_norm = posixpath.normpath(drive_mount)
    root_norm = posixpath.normpath(drive_root)

    if text.startswith(mount_norm + "/") or text == mount_norm:
        return posixpath.normpath(text)
    if text.startswith("MyDrive/") or text == "MyDrive":
        return posixpath.normpath(posixpath.join(mount_norm, text))

    rel = text.lstrip("/")
    return posixpath.normpath(posixpath.join(root_norm, rel))


def build_jobs(
    raw_inputs: list[str],
    drive_mount: str,
    drive_root: str,
    drive_work_root: str,
    local_out_root: Path,
    custom_name: str | None = None,
) -> list[OcrJob]:
    if custom_name and len(raw_inputs) != 1:
        raise PipelineError("--name 参数仅支持单文件任务。")

    jobs: list[OcrJob] = []
    seen_names: dict[str, int] = {}
    work_root_norm = posixpath.normpath(drive_work_root)

    for raw in raw_inputs:
        remote_pdf = resolve_drive_pdf_path(raw, drive_mount, drive_root)
        base_name = sanitize_job_name(custom_name if custom_name else PurePosixPath(remote_pdf).stem)
        count = seen_names.get(base_name, 0)
        seen_names[base_name] = count + 1
        job_name = base_name if count == 0 else f"{base_name}_{count + 1}"

        remote_job_dir = posixpath.join(work_root_norm, job_name)
        remote_zip_dir = posixpath.join(remote_job_dir, "zips")
        remote_merged_dir = posixpath.join(remote_job_dir, "merged")
        remote_bundle_zip = posixpath.join("/tmp/mineru_downloads", f"{job_name}.zip")

        local_extract_dir = (local_out_root / job_name).resolve()
        local_bundle_zip = (local_out_root / f"{job_name}.bundle.zip").resolve()

        jobs.append(
            OcrJob(
                raw_input=raw,
                remote_pdf_path=remote_pdf,
                job_name=job_name,
                remote_zip_dir=remote_zip_dir,
                remote_merged_dir=remote_merged_dir,
                remote_bundle_zip=remote_bundle_zip,
                local_extract_dir=local_extract_dir,
                local_bundle_zip=local_bundle_zip,
            )
        )
    return jobs


def extract_marker_json(output: str, marker: str) -> dict[str, Any] | None:
    """从命令输出中提取最后一条带 marker 前缀的 JSON 载荷。"""
    found: dict[str, Any] | None = None
    for line in output.splitlines():
        idx = line.find(marker)
        if idx != -1:
            payload = line[idx + len(marker) :].strip()
            try:
                found = json.loads(payload)
            except json.JSONDecodeError:
                continue
    return found


def safe_extract_zip(zip_path: Path, dest_dir: Path, logger: RunLogger | None = None) -> tuple[int, Path | None]:
    """防 Zip Slip 路径穿越地解压合并包，返回 (解压文件数, full_book.md 路径)。"""
    if not zip_path.exists() or zip_path.stat().st_size == 0:
        raise PipelineError(f"下载的压缩包不存在或为空: {zip_path}")

    t0 = time.monotonic()
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted_count = 0
    md_path: Path | None = None

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.infolist()
            if not members:
                raise PipelineError(f"下载的压缩包内无任何文件: {zip_path}")

            for info in members:
                if info.is_dir():
                    continue
                target = (dest_root / info.filename).resolve()
                try:
                    target.relative_to(dest_root)
                except ValueError as exc:
                    raise PipelineError(f"检测到非法压缩包路径 (Zip Slip): {info.filename}") from exc

                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted_count += 1
                if info.filename == "full_book.md":
                    md_path = target
    except zipfile.BadZipFile as exc:
        raise PipelineError(f"下载的压缩包损坏，无法解压: {zip_path}") from exc

    if logger is not None:
        logger.debug(
            "EXTRACT",
            f"解压完成: zip={zip_path} ({format_bytes(zip_path.stat().st_size)}) -> "
            f"{dest_root} | files={extracted_count} | md={md_path} | elapsed={time.monotonic() - t0:.2f}s",
        )
    return extracted_count, md_path


class ColabRunner:
    """封装 google-colab-cli (colab) 的调用、流式日志、耗时统计、抢卡重试、断连自愈与远程探测。"""

    def __init__(
        self,
        colab_bin: str,
        session: str,
        gpu: str,
        logger: RunLogger,
        high_mem: bool = False,
        gpu_retries: int = DEFAULT_GPU_RETRIES,
        gpu_retry_delay: float = DEFAULT_GPU_RETRY_DELAY,
        gpu_fallback: list[str] | None = None,
        exec_retries: int = DEFAULT_EXEC_RETRIES,
        exec_retry_delay: float = DEFAULT_EXEC_RETRY_DELAY,
        hang_grace_seconds: float = DEFAULT_HANG_GRACE_SECONDS,
        filter_remote_noise: bool = True,
        dry_run: bool = False,
    ) -> None:
        self.colab_bin = colab_bin
        self.session = session
        self.requested_gpu = gpu
        self.gpu = gpu
        self.logger = logger
        self.high_mem = high_mem
        self.gpu_retries = max(1, gpu_retries)
        self.gpu_retry_delay = max(0.0, gpu_retry_delay)
        self.gpu_fallback = [g.strip() for g in (gpu_fallback or []) if g.strip()]
        self.exec_retries = max(1, exec_retries)
        self.exec_retry_delay = max(0.0, exec_retry_delay)
        self.hang_grace_seconds = max(0.5, hang_grace_seconds)
        self.filter_remote_noise = filter_remote_noise
        self.dry_run = dry_run
        self.session_active = False
        self.gpu_attempts: list[dict[str, Any]] = []
        self.exec_disconnect_retries: list[dict[str, Any]] = []

    def verify_cli_available(self) -> None:
        if self.dry_run:
            self.logger.debug("CLI", f"dry-run 模式跳过 colab 可执行文件校验 ({self.colab_bin})")
            return
        if os.path.sep in self.colab_bin:
            if not (Path(self.colab_bin).is_file() and os.access(self.colab_bin, os.X_OK)):
                raise PipelineError(f"指定的 colab 可执行文件不可用: {self.colab_bin}")
            self.logger.debug("CLI", f"使用指定 colab 路径: {self.colab_bin}")
            return
        resolved = shutil.which(self.colab_bin)
        if resolved is None:
            raise PipelineError(
                f"未在 PATH 中找到 `{self.colab_bin}` 命令。\n"
                "请先安装 google-colab-cli（例如: `uv tool install google-colab-cli` 或 `pip install google-colab-cli`），\n"
                "或通过 `--colab-bin /path/to/colab` / 环境变量 `COLAB_BIN` 指定路径。"
            )
        self.logger.debug("CLI", f"解析到 colab 命令: {resolved}")

    @classmethod
    def _detect_ipython_exception(cls, text: str) -> str | None:
        """检测 google-colab-cli 远程 IPython 单元格未捕获异常（即使 CLI 进程错误返回 rc=0）。"""
        clean = ANSI_ESCAPE_RE.sub("", text)
        matches = list(IPYTHON_TRACEBACK_RE.finditer(clean))
        if not matches:
            return None
        last_match = matches[-1]
        exc_name = last_match.group(1)
        tail_text = clean[last_match.start() :]
        tail_lines = [line.strip() for line in tail_text.splitlines() if line.strip()]
        prefix = f"{exc_name}:"
        for line in reversed(tail_lines):
            if line.startswith(prefix):
                return line
        return f"{exc_name}: {cls._extract_concise_error(tail_text)}"

    @staticmethod
    def _is_connection_lost_line(line: str) -> bool:
        clean = ANSI_ESCAPE_RE.sub("", line)
        return "RuntimeError: Connection was lost." in clean

    @classmethod
    def _is_connection_lost_output(cls, text: str) -> bool:
        clean = ANSI_ESCAPE_RE.sub("", text)
        return "RuntimeError: Connection was lost." in clean or (
            "Connection was lost." in clean and "colab_cli" in clean
        )

    @staticmethod
    def _terminate_process(proc: subprocess.Popen[str]) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
        except OSError:
            return
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass

    def _run_stream(
        self,
        args: list[str],
        *,
        stage: str = "COLAB",
        stdin_text: str | None = None,
        capture: bool = False,
        check: bool = True,
        hang_watchdog: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [self.colab_bin, *args]
        cmd_str = format_cmd(cmd)
        if self.dry_run:
            self.logger.info(stage, f"[DRY-RUN] {cmd_str}")
            if stdin_text is not None:
                self.logger.debug(stage, f"[DRY-RUN] stdin ({len(stdin_text)} chars):\n{stdin_text.rstrip()}")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        self.logger.debug(
            stage,
            f"CMD_START capture={capture} watchdog={hang_watchdog} "
            f"stdin_chars={len(stdin_text) if stdin_text else 0} cmd={cmd_str}",
        )
        if stdin_text is not None:
            self.logger.debug(stage, f"CMD_STDIN:\n{stdin_text.rstrip()}")

        t0 = time.monotonic()
        if capture and not hang_watchdog:
            proc = subprocess.run(
                cmd,
                input=stdin_text,
                capture_output=True,
                text=True,
                check=False,
            )
            elapsed = time.monotonic() - t0
            self.logger.debug(stage, f"CMD_END rc={proc.returncode} elapsed={elapsed:.2f}s cmd={cmd_str}")
            if proc.stdout:
                self.logger.debug(stage, f"CMD_STDOUT:\n{proc.stdout.rstrip()}")
            if proc.stderr:
                self.logger.debug(stage, f"CMD_STDERR:\n{proc.stderr.rstrip()}")
            if check and proc.returncode != 0:
                detail = self._extract_concise_error(f"{proc.stdout}\n{proc.stderr}")
                raise PipelineError(f"命令执行失败 (exit={proc.returncode}): {cmd_str}\n{detail}")
            return proc

        proc_stream = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if stdin_text is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc_stream.stdout is not None
        if stdin_text is not None and proc_stream.stdin is not None:
            try:
                proc_stream.stdin.write(stdin_text)
            except BrokenPipeError:
                pass
            finally:
                try:
                    proc_stream.stdin.close()
                except OSError:
                    pass

        lines: list[str] = []
        noise_filter = RemoteNoiseFilter(enabled=(not capture and self.filter_remote_noise))
        hang_timer: threading.Timer | None = None
        killed_due_to_hang = False

        def _kill_if_hung() -> None:
            nonlocal killed_due_to_hang
            if proc_stream.poll() is None:
                killed_due_to_hang = True
                self.logger.warn(
                    stage,
                    f"⚠️ 检测到 colab 子进程在 Connection was lost 后超过 {self.hang_grace_seconds:g}s "
                    "仍未退出（疑似内部线程挂起），自动终止残留进程...",
                )
                self._terminate_process(proc_stream)

        try:
            for line in proc_stream.stdout:
                lines.append(line)
                if not capture:
                    if not noise_filter.should_suppress(line):
                        self.logger.remote_line(stage, line)
                        if not line.startswith((PROBE_MARKER, DRIVE_CHECK_MARKER, CHECK_PDF_MARKER, LIST_PDF_MARKER, BUNDLE_MARKER)):
                            print(line, end="", flush=True)
                if hang_watchdog and hang_timer is None and self._is_connection_lost_line(line):
                    hang_timer = threading.Timer(self.hang_grace_seconds, _kill_if_hung)
                    hang_timer.daemon = True
                    hang_timer.start()
            returncode = proc_stream.wait()
        finally:
            if hang_timer is not None:
                hang_timer.cancel()
            if proc_stream.poll() is None:
                self._terminate_process(proc_stream)

        elapsed = time.monotonic() - t0
        combined = "".join(lines)
        if capture and combined:
            self.logger.debug(stage, f"CMD_OUTPUT:\n{combined.rstrip()}")
        self.logger.debug(
            stage,
            f"CMD_END rc={returncode} elapsed={elapsed:.2f}s output_lines={len(lines)} "
            f"suppressed_noise_lines={noise_filter.suppressed_count} "
            f"killed_due_to_hang={killed_due_to_hang} cmd={cmd_str}",
        )
        if check and returncode != 0:
            detail = self._extract_concise_error(combined)
            raise PipelineError(f"命令执行失败 (exit={returncode}, 耗时 {elapsed:.1f}s): {cmd_str}\n{detail}")
        return subprocess.CompletedProcess(cmd, returncode, combined, "")

    def _run_exec_with_retry(
        self,
        args: list[str],
        *,
        stage: str,
        stdin_text: str | None = None,
        capture: bool = False,
        check: bool = True,
        retry_on_disconnect: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        """执行 `colab exec`，带断连挂起看门狗与 WebSocket 瞬断自动重连重试。"""
        max_attempts = self.exec_retries if (retry_on_disconnect and not self.dry_run) else 1
        last_res: subprocess.CompletedProcess[str] | None = None

        for attempt in range(1, max_attempts + 1):
            t0 = time.monotonic()
            res = self._run_stream(
                args,
                stage=stage,
                stdin_text=stdin_text,
                capture=capture,
                check=False,
                hang_watchdog=True,
            )
            last_res = res
            combined = f"{res.stdout}\n{res.stderr}"
            remote_exc = self._detect_ipython_exception(combined) if not self.dry_run else None

            if res.returncode == 0 and remote_exc is None:
                if attempt > 1:
                    self.logger.info(stage, f"✅ WebSocket 重连后执行成功（第 {attempt}/{max_attempts} 次尝试）。")
                return res

            if res.returncode == 0 and remote_exc is not None:
                # google-colab-cli 在远程单元抛未捕获异常时仍可能返回 rc=0，主动拦截为非零失败
                self.logger.error(
                    stage,
                    f"检测到远程脚本抛出未捕获异常（colab 返回 rc=0）: {remote_exc}",
                    console=False,
                )
                last_res = subprocess.CompletedProcess(res.args, 1, res.stdout, res.stderr)
                break

            if retry_on_disconnect and self._is_connection_lost_output(combined):
                self.exec_disconnect_retries.append(
                    {
                        "stage": stage,
                        "attempt": attempt,
                        "max_attempts": max_attempts,
                        "returncode": res.returncode,
                        "elapsed_s": round(time.monotonic() - t0, 2),
                    }
                )
                if attempt < max_attempts:
                    self.logger.warn(
                        stage,
                        f"⚠️ 检测到 Colab WebSocket 瞬时断连 (第 {attempt}/{max_attempts} 次)，"
                        f"{self.exec_retry_delay:g}s 后自动重连重试...",
                    )
                    if self.exec_retry_delay > 0:
                        time.sleep(self.exec_retry_delay)
                    continue
            break

        assert last_res is not None
        if check and last_res.returncode != 0:
            combined = f"{last_res.stdout}\n{last_res.stderr}"
            detail = self._detect_ipython_exception(combined) or self._extract_concise_error(combined)
            raise PipelineError(
                f"远程执行失败 [{stage}] (exit={last_res.returncode}): {format_cmd([self.colab_bin, *args])}\n{detail}"
            )
        return last_res

    def exec_code(
        self,
        code: str,
        *,
        stage: str = "EXEC",
        timeout: int = 60,
        env_vars: dict[str, str] | None = None,
        capture: bool = True,
        check: bool = True,
        retry_on_disconnect: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        args = ["exec", "-s", self.session, "--timeout", str(timeout)]
        for k, v in (env_vars or {}).items():
            args.extend(["--env", f"{k}={v}"])
        return self._run_exec_with_retry(
            args,
            stage=stage,
            stdin_text=code,
            capture=capture,
            check=check,
            retry_on_disconnect=retry_on_disconnect,
        )

    def exec_file(
        self,
        script_path: Path,
        *,
        stage: str,
        timeout: int = 0,
        env_vars: dict[str, str] | None = None,
        retry_on_disconnect: bool = True,
    ) -> None:
        if not script_path.exists():
            raise PipelineError(f"找不到 Pipeline 脚本: {script_path}")
        if env_vars:
            self.logger.json_block("DEBUG", stage, f"传递给 {script_path.name} 的环境变量", env_vars)
        args = ["exec", "-s", self.session, "--timeout", str(timeout)]
        for k, v in (env_vars or {}).items():
            args.extend(["--env", f"{k}={v}"])
        args.extend(["-f", str(script_path)])
        self._run_exec_with_retry(
            args,
            stage=stage,
            capture=False,
            check=True,
            retry_on_disconnect=retry_on_disconnect,
        )

    def _discover_supported_gpus(self) -> list[tuple[str, str]]:
        """结合内置官方列表与 `colab new --help` 动态探测支持的 GPU 类型。"""
        catalog: list[tuple[str, str]] = list(COLAB_SUPPORTED_GPUS)
        known_upper = {name.upper() for name, _ in catalog}
        if self.dry_run:
            return catalog
        res = self._run_stream(["new", "--help"], stage="GPU_HELP", capture=True, check=False)
        help_text = f"{res.stdout}\n{res.stderr}"
        # 兼容形如 `--gpu {T4,L4,A100,H100,G4}` 或 `T4, L4, A100, ...` 的帮助输出
        m = re.search(r"--gpu[^\n]*?\{([^}]+)\}", help_text)
        if m:
            for item in m.group(1).split(","):
                token = item.strip()
                if token and token.upper() not in known_upper and token.lower() != "none":
                    catalog.append((token, "Colab CLI 帮助信息中列出的 GPU"))
                    known_upper.add(token.upper())
        return catalog

    @staticmethod
    def _is_auth_error(text: str) -> bool:
        lower = text.lower()
        return any(k in lower for k in ("not authenticated", "login", "oauth", "credential", "unauthorized"))

    @staticmethod
    def _is_invalid_gpu_error(text: str) -> bool:
        lower = text.lower()
        return any(
            k in lower
            for k in ("invalid choice", "unsupported gpu", "unknown gpu", "invalid gpu", "not a valid gpu")
        )

    @staticmethod
    def _extract_concise_error(text: str) -> str:
        """从 colab 输出中提取精简错误原因，过滤标准/Rich 方框 Traceback 栈帧以免刷屏控制台。"""
        clean = ANSI_ESCAPE_RE.sub("", text)
        lines = [line.strip() for line in clean.splitlines() if line.strip()]
        if not lines:
            return "(无错误输出)"

        # google-colab-cli 使用 Typer/Rich 方框 Traceback，实质异常紧跟在最后一个 `╰...╯` 边框之后
        rich_end_idx = -1
        for idx, line in enumerate(lines):
            if line.startswith("╰") and line.endswith("╯"):
                rich_end_idx = idx
        if rich_end_idx != -1 and rich_end_idx + 1 < len(lines):
            tail = " ".join(lines[rich_end_idx + 1 :])
            return re.sub(r"\s+", " ", tail).strip()

        filtered = [
            line
            for line in lines
            if not line.startswith(("Traceback (most recent call last):", "╭", "│", "╰"))
            and not re.match(r'^File ".*", line \d+', line)
            and not (set(line) <= {"^", "~", "-", "─"})
        ]
        return filtered[-1] if filtered else lines[-1]

    def _prompt_gpu_switch(self, failed_gpus: set[str]) -> str | None:
        """展示 Colab 支持的 GPU 列表并交互式询问用户是否更换 GPU。

        返回:
            新的 GPU 名称（或当前 GPU 表示继续重试）；返回 None 表示用户放弃退出。
        """
        catalog = self._discover_supported_gpus()
        failed_upper = {g.upper() for g in failed_gpus}
        current_upper = self.gpu.upper()

        lines = [
            f"\n❌ GPU `{self.gpu}` 连续尝试 {self.gpu_retries} 次仍未抢到。",
            "\n📋 Colab CLI 支持的 GPU 列表:",
        ]
        for idx, (gpu_name, desc) in enumerate(catalog, start=1):
            tags: list[str] = []
            if gpu_name.upper() == current_upper:
                tags.append("当前")
            if gpu_name.upper() in failed_upper:
                tags.append("已失败")
            tag_str = f"  [{' / '.join(tags)}]" if tags else ""
            lines.append(f"  [{idx}] {gpu_name:<5} - {desc}{tag_str}")
        lines.append("  [0] none  - 不使用 GPU（CPU 运行时，MinerU 推理极慢，仅作兜底）")
        self.logger.warn("SESSION_NEW", "\n".join(lines))
        self.logger.json_block(
            "INFO",
            "SESSION_NEW",
            "GPU 抢占耗尽，等待用户决策",
            {
                "current_gpu": self.gpu,
                "failed_gpus": sorted(failed_gpus),
                "supported_gpus": [g for g, _ in catalog],
            },
        )

        prompt = (
            f"\n是否更换 GPU 继续尝试？请输入编号(1-{len(catalog)}/0)或 GPU 名称 "
            f"（输入 r 继续重试 {self.gpu}，直接回车或输入 n/q 退出）: "
        )
        while True:
            try:
                choice = input(prompt).strip()
            except EOFError:
                self.logger.warn("SESSION_NEW", "检测到非交互终端 (EOF)，无法询问更换 GPU，自动终止。")
                return None

            self.logger.debug("SESSION_NEW", f"用户 GPU 选择输入: {choice!r}")
            if not choice or choice.lower() in ("n", "no", "q", "quit", "exit"):
                self.logger.info("SESSION_NEW", "用户选择不再更换 GPU，结束本次任务。")
                return None
            if choice.lower() in ("r", "retry"):
                self.logger.info("SESSION_NEW", f"🔄 用户选择继续重试当前 GPU: {self.gpu}")
                return self.gpu
            if choice == "0" or choice.lower() in ("none", "cpu"):
                self.logger.info("SESSION_NEW", "🔄 用户选择切换为 CPU 运行时 (GPU=none)")
                return "none"
            if choice.isdigit():
                idx = int(choice)
                if 1 <= idx <= len(catalog):
                    selected = catalog[idx - 1][0]
                    self.logger.info("SESSION_NEW", f"🔄 用户选择更换 GPU: {self.gpu} -> {selected}")
                    return selected
                self.logger.warn("SESSION_NEW", f"⚠️ 编号超出范围: {idx}（有效范围 0-{len(catalog)}）")
                continue

            # 支持直接输入 GPU 名称（不区分大小写；若不在内置列表也允许作为自定义名称透传）
            matched = next((name for name, _ in catalog if name.upper() == choice.upper()), None)
            selected = matched if matched is not None else choice
            self.logger.info("SESSION_NEW", f"🔄 用户选择更换 GPU: {self.gpu} -> {selected}")
            return selected

    def new_session(self) -> None:
        if self.dry_run:
            args = ["new", "-s", self.session]
            if self.gpu and self.gpu.lower() != "none":
                args.extend(["--gpu", self.gpu])
            if self.high_mem:
                args.append("--high-mem")
            self.logger.info(
                "SESSION",
                f"🚀 正在创建 Colab 会话 `{self.session}` (GPU={self.gpu}, 最多重试 {self.gpu_retries} 次)...",
            )
            self._run_stream(args, stage="SESSION_NEW", capture=False, check=True)
            self.session_active = True
            return

        failed_gpus: set[str] = set()
        fallback_queue = list(self.gpu_fallback)

        while True:
            cur_gpu = self.gpu
            args = ["new", "-s", self.session]
            if cur_gpu and cur_gpu.lower() != "none":
                args.extend(["--gpu", cur_gpu])
            if self.high_mem:
                args.append("--high-mem")

            last_err_summary = ""
            for attempt in range(1, self.gpu_retries + 1):
                self.logger.info(
                    "SESSION",
                    f"🚀 正在创建 Colab 会话 `{self.session}` (GPU={cur_gpu}，第 {attempt}/{self.gpu_retries} 次尝试)...",
                )
                t0 = time.monotonic()
                # 使用 capture=True，将 colab 失败时的完整 Traceback 仅写入日志文件，避免在控制台刷屏
                res = self._run_stream(args, stage="SESSION_NEW", capture=True, check=False)
                elapsed = round(time.monotonic() - t0, 2)
                combined_out = f"{res.stdout}\n{res.stderr}".strip()
                last_err_summary = self._extract_concise_error(combined_out) if res.returncode != 0 else ""

                self.gpu_attempts.append(
                    {
                        "gpu": cur_gpu,
                        "attempt": attempt,
                        "max_attempts": self.gpu_retries,
                        "returncode": res.returncode,
                        "elapsed_s": elapsed,
                        "error_summary": last_err_summary,
                    }
                )

                if res.returncode == 0:
                    self.logger.info(
                        "SESSION",
                        f"✅ Colab 会话 `{self.session}` 创建成功 (GPU={cur_gpu}，第 {attempt} 次尝试，耗时 {elapsed:.1f}s)",
                    )
                    self.session_active = True
                    return

                if self._is_auth_error(combined_out):
                    raise PipelineError(f"Colab CLI 认证异常，请先登录认证: {last_err_summary}")

                if self._is_invalid_gpu_error(combined_out):
                    self.logger.warn(
                        "SESSION_NEW",
                        f"⚠️ Colab CLI 不识别 GPU 类型 `{cur_gpu}` ({last_err_summary})，跳过后续重试。",
                    )
                    break

                self.logger.warn(
                    "SESSION_NEW",
                    f"⚠️ 申请 GPU={cur_gpu} 失败 (第 {attempt}/{self.gpu_retries} 次，exit={res.returncode}，"
                    f"耗时 {elapsed:.1f}s) — {last_err_summary}（完整堆栈已写入日志）",
                )
                if attempt < self.gpu_retries and self.gpu_retry_delay > 0:
                    self.logger.info(
                        "SESSION_NEW",
                        f"⏳ 等待 {self.gpu_retry_delay:g}s 后进行第 {attempt + 1}/{self.gpu_retries} 次抢卡尝试...",
                    )
                    time.sleep(self.gpu_retry_delay)

            failed_gpus.add(cur_gpu)

            # 若配置了 --gpu-fallback，优先按顺序自动切换
            next_fallback: str | None = None
            while fallback_queue:
                cand = fallback_queue.pop(0)
                if cand.upper() not in {g.upper() for g in failed_gpus}:
                    next_fallback = cand
                    break

            if next_fallback is not None:
                self.logger.info(
                    "SESSION_NEW",
                    f"🔄 GPU `{cur_gpu}` 多次尝试失败，按 --gpu-fallback 自动切换至 `{next_fallback}`...",
                )
                self.gpu = next_fallback
                continue

            next_gpu = self._prompt_gpu_switch(failed_gpus)
            if next_gpu is None:
                raise PipelineError(
                    f"未能抢到可用 GPU（已尝试: {', '.join(sorted(failed_gpus))}），"
                    f"最后错误: {last_err_summary or '(无额外输出)'}（完整堆栈请查看日志）"
                )
            self.gpu = next_gpu

    def _check_drive_mounted(self, drive_mount: str) -> bool:
        """实测远程 VM 上 Google Drive 是否真正处于挂载状态。"""
        if self.dry_run:
            return True
        code = (
            "import json, os\n"
            f"mounted = os.path.ismount({drive_mount!r})\n"
            f"print({DRIVE_CHECK_MARKER!r} + json.dumps({{'mounted': mounted}}), flush=True)\n"
        )
        res = self.exec_code(code, stage="DRIVE_CHECK", timeout=30, capture=True, check=False)
        if res.returncode != 0:
            return False
        parsed = extract_marker_json(f"{res.stdout}\n{res.stderr}", DRIVE_CHECK_MARKER)
        return bool(parsed and parsed.get("mounted"))

    def mount_drive(self, drive_mount: str) -> None:
        args = ["drivemount", "-s", self.session]
        if posixpath.normpath(drive_mount) != DEFAULT_DRIVE_MOUNT:
            args.append(drive_mount)
        if self.dry_run:
            self.logger.info("DRIVE", f"💾 正在挂载 Google Drive -> {drive_mount} ...")
            self._run_stream(args, stage="DRIVE_MOUNT", capture=False, check=True)
            return

        attempt = 0
        while True:
            attempt += 1
            suffix = "" if attempt == 1 else f"（第 {attempt} 次尝试）"
            self.logger.info("DRIVE", f"💾 正在挂载 Google Drive -> {drive_mount} ...{suffix}")
            res = self._run_stream(args, stage="DRIVE_MOUNT", capture=False, check=False)
            combined = f"{res.stdout}\n{res.stderr}"
            remote_exc = self._detect_ipython_exception(combined)

            if self._check_drive_mounted(drive_mount):
                self.logger.info("DRIVE", f"✅ 已确认 Google Drive 挂载成功: {drive_mount}")
                time.sleep(1.0)
                return

            reason = remote_exc or (
                self._extract_concise_error(combined) if res.returncode != 0 else "挂载后未检测到有效挂载点"
            )
            self.logger.warn(
                "DRIVE",
                f"\n⚠️ Google Drive 挂载失败: {reason}\n"
                "   （常见原因：浏览器 OAuth 授权耗时超过 Colab 默认 2 分钟超时 `timeout_ms=120000`）",
            )
            prompt = (
                f"当前会话 `{self.session}` (GPU={self.gpu}) 仍保持存活。"
                "按回车立即重新挂载 Google Drive，输入 q 退出: "
            )
            try:
                choice = input(prompt).strip().lower()
            except EOFError:
                self.logger.warn("DRIVE", "检测到非交互终端 (EOF)，无法重试 Drive 挂载。")
                raise PipelineError(f"Google Drive 挂载失败 ({drive_mount}): {reason}")

            self.logger.debug("DRIVE", f"用户 Drive 重挂选择: {choice!r}")
            if choice in ("q", "quit", "exit", "n", "no"):
                raise PipelineError(f"Google Drive 挂载失败 ({drive_mount})，用户选择退出: {reason}")

    def download(self, remote_path: str, local_path: Path) -> None:
        if not self.dry_run:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            if local_path.exists():
                local_path.unlink()
        args = ["download", "-s", self.session, remote_path, str(local_path)]
        self.logger.info("DOWNLOAD", f"⬇️ 正在下载 {remote_path} -> {local_path} ...")
        self._run_stream(args, stage="DOWNLOAD", capture=False, check=True)
        if not self.dry_run and local_path.exists():
            self.logger.debug(
                "DOWNLOAD",
                f"下载完成，本地文件大小: {format_bytes(local_path.stat().st_size)} ({local_path})",
            )

    def stop_session(self) -> None:
        args = ["stop", "-s", self.session]
        self.logger.info("SESSION", f"🛑 正在停止 Colab 会话 `{self.session}` 释放资源...")
        self._run_stream(args, stage="SESSION_STOP", capture=False, check=False)
        self.session_active = False

    def probe_session(
        self,
        drive_mount: str,
        local_models_dir: str,
        env_state_file: str,
    ) -> dict[str, Any] | None:
        """探测会话是否存活以及 Drive/MinerU/模型状态。返回 None 表示会话不存在或未连接。"""
        if self.dry_run:
            self.logger.info("PROBE", f"[DRY-RUN] 探测会话 `{self.session}` 状态")
            return None

        probe_code = (
            "import json, os, shutil\n"
            "from pathlib import Path\n"
            f"drive_mount = {drive_mount!r}\n"
            f"local_models = Path({local_models_dir!r})\n"
            f"env_state = Path({env_state_file!r})\n"
            "gpu = ''\n"
            "try:\n"
            "    import subprocess\n"
            "    r = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], "
            "capture_output=True, text=True, timeout=5)\n"
            "    if r.returncode == 0:\n"
            "        gpu = r.stdout.strip().splitlines()[0] if r.stdout.strip() else ''\n"
            "except Exception:\n"
            "    pass\n"
            "info = {\n"
            "    'drive_mounted': os.path.ismount(drive_mount),\n"
            "    'mineru_installed': shutil.which('mineru-kit') is not None,\n"
            "    'models_ready': (local_models / '.copy_complete').exists(),\n"
            "    'env_state_ready': env_state.exists(),\n"
            "    'gpu': gpu,\n"
            "}\n"
            f"print({PROBE_MARKER!r} + json.dumps(info, ensure_ascii=False), flush=True)\n"
        )
        res = self.exec_code(probe_code, stage="PROBE", timeout=30, capture=True, check=False)
        if res.returncode != 0:
            err_text = (res.stderr or res.stdout or "").strip()
            lower_err = err_text.lower()
            if any(k in lower_err for k in ("not authenticated", "login", "oauth", "credential", "unauthorized")):
                raise PipelineError(f"Colab CLI 认证异常，请先登录认证:\n{err_text}")
            self.logger.debug("PROBE", f"探测返回非零 (rc={res.returncode})，判定会话不存在或未激活")
            return None

        combined = f"{res.stdout}\n{res.stderr}"
        parsed = extract_marker_json(combined, PROBE_MARKER)
        if parsed is None:
            self.logger.warn("PROBE", "探测命令返回 0 但未解析到 PROBE_MARKER，将按未就绪处理。", console=False)
            return None
        self.logger.json_block("DEBUG", "PROBE", "远程会话探测结果", parsed)
        self.session_active = True
        return parsed


def ensure_session_and_drive_ready(
    runner: ColabRunner,
    logger: RunLogger,
    *,
    drive_mount: str,
    local_models_dir: str,
    env_state_file: str,
) -> dict[str, Any]:
    """确保 Colab 会话存活且 Google Drive 已挂载，返回远程环境探测状态。"""
    logger.info("ENV", f"🔎 检查 Colab 会话 `{runner.session}` 状态...")
    state = runner.probe_session(drive_mount, local_models_dir, env_state_file)

    if state is None:
        logger.info("ENV", f"ℹ️ 未检测到活跃会话 `{runner.session}`，将自动新建并初始化。")
        runner.new_session()
        runner.mount_drive(drive_mount)
        state = {
            "drive_mounted": True,
            "mineru_installed": False,
            "models_ready": False,
            "env_state_ready": False,
            "gpu": runner.gpu,
        }
    else:
        gpu_desc = state.get("gpu") or "unknown"
        logger.info(
            "ENV",
            f"✅ 复用已有会话 `{runner.session}` (GPU={gpu_desc}, "
            f"Drive={state['drive_mounted']}, MinerU={state['mineru_installed']}, "
            f"Models={state['models_ready']})",
        )
        if not state.get("drive_mounted"):
            runner.mount_drive(drive_mount)
            state["drive_mounted"] = True
    return state


def ensure_mineru_ready(
    runner: ColabRunner,
    logger: RunLogger,
    state: dict[str, Any],
    *,
    drive_mount: str,
    drive_models_dir: str,
    local_models_dir: str,
    env_state_file: str,
    disable_cudnn: bool,
    force_setup: bool,
) -> None:
    """按需运行 Cell1（安装 MinerU）和 Cell2（同步模型与环境契约）。"""
    if force_setup or not state.get("mineru_installed"):
        logger.info("CELL1", "\n=== Step 1/4: 安装依赖 (Cell1.py) ===")
        runner.exec_file(
            CELL1_PATH,
            stage="CELL1",
            timeout=0,
            env_vars={"DRIVE_MOUNT_POINT": drive_mount},
        )
    else:
        logger.info("CELL1", "⏭️ 跳过 Cell1.py（MinerU 已安装）。")

    if force_setup or not (state.get("models_ready") and state.get("env_state_ready")):
        logger.info("CELL2", "\n=== Step 2/4: 同步模型到本地高速盘并配置环境 (Cell2.py) ===")
        runner.exec_file(
            CELL2_PATH,
            stage="CELL2",
            timeout=0,
            env_vars={
                "DRIVE_MODELS_DIR": drive_models_dir,
                "LOCAL_MODELS_DIR": local_models_dir,
                "MINERU_ENV_STATE_FILE": env_state_file,
                "MINERU_DISABLE_CUDNN": "1" if disable_cudnn else "0",
            },
        )
    else:
        logger.info("CELL2", "⏭️ 跳过 Cell2.py（本地高速盘模型与环境契约已就绪）。")


def ensure_environment_ready(
    runner: ColabRunner,
    logger: RunLogger,
    *,
    drive_mount: str,
    drive_models_dir: str,
    local_models_dir: str,
    env_state_file: str,
    disable_cudnn: bool,
    force_setup: bool,
    need_mineru: bool = True,
) -> dict[str, Any]:
    """确保 Colab 会话存活、Drive 已挂载，并按需运行 Cell1 & Cell2。"""
    state = ensure_session_and_drive_ready(
        runner,
        logger,
        drive_mount=drive_mount,
        local_models_dir=local_models_dir,
        env_state_file=env_state_file,
    )
    if not need_mineru:
        logger.debug("ENV", "need_mineru=False，跳过 Cell1 / Cell2 检查")
        return state

    ensure_mineru_ready(
        runner,
        logger,
        state,
        drive_mount=drive_mount,
        drive_models_dir=drive_models_dir,
        local_models_dir=local_models_dir,
        env_state_file=env_state_file,
        disable_cudnn=disable_cudnn,
        force_setup=force_setup,
    )
    return state


def list_drive_pdfs(
    runner: ColabRunner,
    logger: RunLogger,
    target_dir: str,
    max_depth: int = 2,
) -> list[dict[str, Any]]:
    """列出 Google Drive 指定目录下的 PDF 文件。"""
    if runner.dry_run:
        logger.info("LIST_DRIVE", f"[DRY-RUN] 列出云盘 PDF 目录: {target_dir}")
        return []

    code = (
        "import json, os\n"
        "from pathlib import Path\n"
        f"base = Path({target_dir!r})\n"
        f"max_depth = {max_depth!r}\n"
        "if not base.exists():\n"
        f"    print({LIST_PDF_MARKER!r} + json.dumps({{'exists': False, 'files': []}}, ensure_ascii=False), flush=True)\n"
        "else:\n"
        "    items = []\n"
        "    base_depth = len(base.parts)\n"
        "    for root, dirs, files in os.walk(base):\n"
        "        cur = Path(root)\n"
        "        depth = len(cur.parts) - base_depth\n"
        "        dirs[:] = sorted(d for d in dirs if not d.startswith('.'))\n"
        "        if depth >= max_depth:\n"
        "            dirs[:] = []\n"
        "        for f in sorted(files):\n"
        "            if f.lower().endswith('.pdf'):\n"
        "                fp = cur / f\n"
        "                try:\n"
        "                    sz = fp.stat().st_size\n"
        "                except OSError:\n"
        "                    sz = 0\n"
        "                items.append({'path': str(fp), 'rel': str(fp.relative_to(base)), 'size': sz})\n"
        f"    print({LIST_PDF_MARKER!r} + json.dumps({{'exists': True, 'files': items}}, ensure_ascii=False), flush=True)\n"
    )
    res = runner.exec_code(code, stage="LIST_DRIVE", timeout=60, capture=True, check=True)
    data = extract_marker_json(f"{res.stdout}\n{res.stderr}", LIST_PDF_MARKER)
    if not data or not data.get("exists"):
        raise PipelineError(f"云盘目录不存在: {target_dir}")
    files = list(data.get("files", []))
    logger.json_block("DEBUG", "LIST_DRIVE", f"目录 {target_dir} 扫描结果 ({len(files)} 个)", files)
    return files


def resolve_and_verify_remote_inputs(
    runner: ColabRunner,
    logger: RunLogger,
    raw_inputs: list[str],
    *,
    drive_mount: str,
    drive_root: str,
    download_only: bool = False,
) -> list[str]:
    """校验远程 Google Drive 输入路径；若是目录则仅扫描该当前目录下的所有 PDF 并展开。"""
    normalized_paths = [resolve_drive_pdf_path(raw, drive_mount, drive_root) for raw in raw_inputs]
    if runner.dry_run:
        logger.info(
            "VERIFY_PDF",
            f"[DRY-RUN] 校验/展开云盘输入路径（若为目录将仅扫描当前目录下所有 PDF）: {', '.join(normalized_paths)}",
        )
        return normalized_paths

    code = (
        "import json, re\n"
        "from pathlib import Path\n"
        f"paths = {normalized_paths!r}\n"
        "def nat_key(name):\n"
        "    return ([int(s) if s.isdigit() else s.lower() for s in re.split(r'(\\d+)', name)], name)\n"
        "results = []\n"
        "for p_str in paths:\n"
        "    p = Path(p_str)\n"
        "    if p.is_dir():\n"
        "        pdfs = []\n"
        "        subdirs = []\n"
        "        for child in p.iterdir():\n"
        "            if child.name.startswith('.'):\n"
        "                continue\n"
        "            if child.is_file() and child.suffix.lower() == '.pdf':\n"
        "                try:\n"
        "                    sz = child.stat().st_size\n"
        "                except OSError:\n"
        "                    sz = 0\n"
        "                pdfs.append({'path': str(child), 'name': child.name, 'size': sz})\n"
        "            elif child.is_dir():\n"
        "                subdirs.append(child.name)\n"
        "        pdfs.sort(key=lambda item: nat_key(item['name']))\n"
        "        subdirs.sort(key=nat_key)\n"
        "        results.append({'path': p_str, 'kind': 'dir', 'files': pdfs, 'subdirs': subdirs[:10]})\n"
        "    elif p.is_file():\n"
        "        try:\n"
        "            sz = p.stat().st_size\n"
        "        except OSError:\n"
        "            sz = 0\n"
        "        results.append({'path': p_str, 'kind': 'file', 'size': sz})\n"
        "    else:\n"
        "        sugg = []\n"
        "        if p.parent.is_dir():\n"
        "            sugg = sorted(\n"
        "                [f.name for f in p.parent.iterdir() if not f.name.startswith('.') and f.is_file() and f.suffix.lower() == '.pdf'],\n"
        "                key=nat_key,\n"
        "            )[:20]\n"
        "        results.append({'path': p_str, 'kind': 'missing', 'suggestions': sugg})\n"
        f"print({CHECK_PDF_MARKER!r} + json.dumps({{'results': results}}, ensure_ascii=False), flush=True)\n"
    )
    res = runner.exec_code(code, stage="VERIFY_PDF", timeout=60, capture=True, check=True)
    data = extract_marker_json(f"{res.stdout}\n{res.stderr}", CHECK_PDF_MARKER)
    if not data or "results" not in data:
        raise PipelineError("无法解析远程 PDF/目录 校验结果。")
    logger.json_block("DEBUG", "VERIFY_PDF", "远程 PDF/目录 校验与展开结果", data)

    expanded_paths: list[str] = []
    seen_paths: set[str] = set()
    error_msgs: list[str] = []

    def _add_unique(path_str: str) -> bool:
        norm = posixpath.normpath(path_str)
        if norm in seen_paths:
            logger.debug("VERIFY_PDF", f"跳过重复 PDF 路径: {norm}")
            return False
        seen_paths.add(norm)
        expanded_paths.append(norm)
        return True

    for item in data["results"]:
        kind = item.get("kind")
        p_str = item["path"]
        if kind == "dir":
            files = sorted(item.get("files", []), key=lambda f: natural_sort_key(f["name"]))
            if not files:
                msg = f"云盘目录中未找到 PDF 文件（仅扫描当前目录，不递归子目录）: {p_str}"
                subdirs = item.get("subdirs") or []
                if subdirs:
                    msg += "\n   该目录下存在子目录（如需处理请直接指定对应子目录）:\n   - " + "\n   - ".join(subdirs)
                error_msgs.append(msg)
                continue
            logger.info(
                "VERIFY_PDF",
                f"📂 已扫描云盘目录: {p_str}（仅当前目录，共发现 {len(files)} 个 PDF）:",
            )
            for idx, f_item in enumerate(files, start=1):
                logger.info(
                    "VERIFY_PDF",
                    f"   [{idx}] {f_item['name']} ({format_bytes(f_item.get('size', 0))})",
                )
                _add_unique(f_item["path"])
        elif kind == "file":
            logger.info("VERIFY_PDF", f"📄 已确认云盘文件: {p_str} ({format_bytes(item.get('size', 0))})")
            _add_unique(p_str)
        else:
            if download_only:
                logger.info(
                    "VERIFY_PDF",
                    f"ℹ️ --download-only 模式：未在云盘检测到源 PDF（将直接按任务名合并/下载已有结果）: {p_str}",
                )
                _add_unique(p_str)
                continue
            msg = f"云盘中找不到文件或目录: {p_str}"
            suggestions = item.get("suggestions") or []
            if suggestions:
                msg += "\n   该目录下现有的 PDF 文件:\n   - " + "\n   - ".join(suggestions)
            error_msgs.append(msg)

    if error_msgs:
        raise PipelineError("\n".join(error_msgs))

    if not expanded_paths:
        raise PipelineError("未解析到任何待处理的 PDF 文件。")

    return expanded_paths


def verify_remote_pdfs(runner: ColabRunner, logger: RunLogger, jobs: list[OcrJob]) -> None:
    """兼容旧接口：统一校验所有目标 PDF 是否存在于 Google Drive。"""
    if runner.dry_run:
        return
    resolve_and_verify_remote_inputs(
        runner,
        logger,
        [j.remote_pdf_path for j in jobs],
        drive_mount=DEFAULT_DRIVE_MOUNT,
        drive_root=DEFAULT_DRIVE_ROOT,
        download_only=False,
    )


def pack_remote_merged_dir(runner: ColabRunner, logger: RunLogger, job: OcrJob) -> dict[str, Any]:
    """在 Colab 本地高速盘将合并后的 full_book.md + images/ 打包为单个 ZIP，加速下载。"""
    if runner.dry_run:
        logger.info("PACK", f"[DRY-RUN] 打包 {job.remote_merged_dir} -> {job.remote_bundle_zip}")
        return {"file_count": 0, "size_bytes": 0, "image_count": 0, "has_md": True}

    pack_code = (
        "import json, os, time, zipfile\n"
        "from pathlib import Path\n"
        f"merged_dir = Path({job.remote_merged_dir!r})\n"
        f"bundle_zip = Path({job.remote_bundle_zip!r})\n"
        "if not merged_dir.is_dir():\n"
        "    raise FileNotFoundError(f'找不到合并输出目录: {merged_dir}')\n"
        "bundle_zip.parent.mkdir(parents=True, exist_ok=True)\n"
        "tmp_zip = bundle_zip.with_suffix('.zip.tmp')\n"
        "tmp_zip.unlink(missing_ok=True)\n"
        "files = sorted(p for p in merged_dir.rglob('*') if p.is_file())\n"
        "if not files:\n"
        "    raise RuntimeError(f'合并目录为空，无可打包文件: {merged_dir}')\n"
        "compressed_exts = {'.jpg', '.jpeg', '.png', '.webp', '.gif', '.zip', '.gz'}\n"
        "print(f'📦 正在打包合并结果 ({len(files)} 个文件) -> {bundle_zip} ...', flush=True)\n"
        "last_report = time.time()\n"
        "image_count = 0\n"
        "has_md = False\n"
        "with zipfile.ZipFile(tmp_zip, 'w') as zf:\n"
        "    for idx, fpath in enumerate(files, start=1):\n"
        "        rel = fpath.relative_to(merged_dir).as_posix()\n"
        "        if rel == 'full_book.md':\n"
        "            has_md = True\n"
        "        elif rel.startswith('images/'):\n"
        "            image_count += 1\n"
        "        ctype = zipfile.ZIP_STORED if fpath.suffix.lower() in compressed_exts else zipfile.ZIP_DEFLATED\n"
        "        zf.write(fpath, arcname=rel, compress_type=ctype)\n"
        "        now = time.time()\n"
        "        if now - last_report >= 10.0 or idx == len(files):\n"
        "            print(f'   打包进度: {idx}/{len(files)}', flush=True)\n"
        "            last_report = now\n"
        "os.replace(tmp_zip, bundle_zip)\n"
        "info = {\n"
        "    'zip_path': str(bundle_zip),\n"
        "    'file_count': len(files),\n"
        "    'size_bytes': bundle_zip.stat().st_size,\n"
        "    'image_count': image_count,\n"
        "    'has_md': has_md,\n"
        "}\n"
        f"print({BUNDLE_MARKER!r} + json.dumps(info, ensure_ascii=False), flush=True)\n"
    )
    res = runner.exec_code(pack_code, stage="PACK", timeout=0, capture=False, check=True)
    info = extract_marker_json(res.stdout, BUNDLE_MARKER)
    if not info:
        raise PipelineError(f"远程打包完成但未能读取打包元信息: {job.remote_bundle_zip}")
    logger.json_block("DEBUG", "PACK", "远程打包元信息", info)
    logger.info(
        "PACK",
        f"✅ 远程打包完成: {info['file_count']} 个文件（含 {info['image_count']} 张图片），"
        f"压缩包大小 {format_bytes(info['size_bytes'])}",
    )
    return info


def cleanup_remote_bundle(runner: ColabRunner, logger: RunLogger, remote_bundle_zip: str) -> None:
    if runner.dry_run:
        logger.info("CLEANUP", f"[DRY-RUN] 清理远程临时包: {remote_bundle_zip}")
        return
    code = f"from pathlib import Path\nPath({remote_bundle_zip!r}).unlink(missing_ok=True)\n"
    runner.exec_code(code, stage="CLEANUP", timeout=30, capture=True, check=False)


def prompt_interactive_inputs(
    runner: ColabRunner,
    logger: RunLogger,
    *,
    drive_mount: str,
    drive_root: str,
    drive_models_dir: str,
    local_models_dir: str,
    env_state_file: str,
    disable_cudnn: bool,
    force_setup: bool,
) -> list[str]:
    """无命令行文件参数时的交互式输入（支持输入 ls 浏览云盘 PDF 并按序号选择）。"""
    cached_pdfs: list[dict[str, Any]] = []
    logger.info("INTERACTIVE", f"📂 当前默认 Google Drive 根目录: {drive_root}")
    print("💡 提示: 可输入 PDF 文件名（如 `预代数_5_8.pdf`）、云盘目录（如 `books/`，仅扫描当前目录下所有 PDF）或完整 `/content/drive/...` 路径。", flush=True)
    print("💡 多个文件或目录请用逗号分隔；输入 `ls [目录]` 浏览云盘 PDF；输入 `q` 退出。\n", flush=True)

    while True:
        try:
            raw = input("请输入待 OCR 的 PDF 或目录（或 ls / q）: ").strip()
        except (EOFError, KeyboardInterrupt):
            logger.info("INTERACTIVE", "用户取消交互输入。")
            return []

        logger.debug("INTERACTIVE", f"用户输入: {raw!r}")
        if not raw:
            continue
        if raw.lower() in ("q", "quit", "exit"):
            logger.info("INTERACTIVE", "用户输入退出指令。")
            return []

        if raw.lower() == "ls" or raw.lower().startswith("ls "):
            sub = raw[2:].strip()
            target_dir = (
                resolve_drive_pdf_path(sub, drive_mount, drive_root)
                if sub
                else drive_root
            )
            ensure_environment_ready(
                runner,
                logger,
                drive_mount=drive_mount,
                drive_models_dir=drive_models_dir,
                local_models_dir=local_models_dir,
                env_state_file=env_state_file,
                disable_cudnn=disable_cudnn,
                force_setup=force_setup,
                need_mineru=False,
            )
            cached_pdfs = list_drive_pdfs(runner, logger, target_dir)
            if not cached_pdfs:
                logger.warn("INTERACTIVE", f"⚠️ 目录 {target_dir} 下未找到 PDF 文件。")
                continue
            print(f"\n📋 {target_dir} 下的 PDF 文件:", flush=True)
            for idx, item in enumerate(cached_pdfs, start=1):
                print(f"  [{idx}] {item['rel']} ({format_bytes(item['size'])})", flush=True)
            print("💡 可直接输入序号（如 `1` 或 `1,3`）、输入 `all` 全选，或输入文件名/目录：\n", flush=True)
            continue

        if raw.lower() in ("all", "*") and cached_pdfs:
            resolved_inputs = [item["path"] for item in cached_pdfs]
            logger.json_block("INFO", "INTERACTIVE", "已全选待处理文件", resolved_inputs)
            return resolved_inputs

        tokens = [t.strip() for t in re.split(r"[,，\n]+", raw) if t.strip()]
        resolved_inputs: list[str] = []
        valid = True
        for tok in tokens:
            if tok.lower() in ("all", "*") and cached_pdfs:
                resolved_inputs.extend(item["path"] for item in cached_pdfs)
            elif tok.isdigit() and cached_pdfs:
                idx = int(tok)
                if 1 <= idx <= len(cached_pdfs):
                    resolved_inputs.append(cached_pdfs[idx - 1]["path"])
                else:
                    logger.warn("INTERACTIVE", f"⚠️ 序号超出范围: {idx}（有效范围 1-{len(cached_pdfs)}）")
                    valid = False
                    break
            else:
                resolved_inputs.append(tok)
        if valid and resolved_inputs:
            logger.json_block("INFO", "INTERACTIVE", "已选择待处理文件", resolved_inputs)
            return resolved_inputs


def run_single_job(
    runner: ColabRunner,
    logger: RunLogger,
    job: OcrJob,
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    job_t0 = time.monotonic()
    result: dict[str, Any] = {
        "job_name": job.job_name,
        "remote_pdf_path": job.remote_pdf_path,
        "remote_zip_dir": job.remote_zip_dir,
        "remote_merged_dir": job.remote_merged_dir,
        "local_extract_dir": str(job.local_extract_dir),
        "status": "running",
        "elapsed_s": 0.0,
        "extracted_files": 0,
        "markdown_path": None,
        "image_count": 0,
        "error": None,
    }

    banner = (
        "\n" + "=" * 72 + "\n"
        f"📘 任务: {job.job_name}\n"
        f"   云盘 PDF     : {job.remote_pdf_path}\n"
        f"   云盘批次目录 : {job.remote_zip_dir}\n"
        f"   云盘合并目录 : {job.remote_merged_dir}\n"
        f"   本地输出目录 : {job.local_extract_dir}\n"
        + "=" * 72
    )
    logger.info("JOB", banner)

    try:
        if not args.download_only:
            logger.info("CELL3", "\n=== Step 3/4: 分批 OCR 解析 (Cell3.py) ===")
            # 显式传入全部环境变量，避免持久 Jupyter kernel 残留上一次任务的值
            cell3_env = {
                "PDF_PATH": job.remote_pdf_path,
                "OUTPUT_DIR": job.remote_zip_dir,
                "TOTAL_PAGES": str(args.total_pages),
                "BATCH_SIZE": str(args.batch_size),
                "TIER": args.tier,
                "OCR_MODE": args.ocr_mode,
                "MINERU_ENV_STATE_FILE": args.env_state_file,
            }
            runner.exec_file(CELL3_PATH, stage="CELL3", timeout=0, env_vars=cell3_env)
        else:
            logger.info("CELL3", "⏭️ --download-only 模式：跳过 Cell3.py。")

        if args.skip_merge:
            logger.info("CELL4", "⏭️ --skip-merge 模式：跳过合并与本地下载。")
            result["status"] = "success_skip_merge"
            result["elapsed_s"] = round(time.monotonic() - job_t0, 2)
            return result

        logger.info("CELL4", "\n=== Step 4/4: 合并 ZIP 并下载到本地 (Cell4.py + colab download) ===")
        cell4_env = {
            "ZIP_DIR": job.remote_zip_dir,
            "MERGED_DIR": job.remote_merged_dir,
        }
        runner.exec_file(CELL4_PATH, stage="CELL4", timeout=0, env_vars=cell4_env)

        pack_remote_merged_dir(runner, logger, job)

        try:
            runner.download(job.remote_bundle_zip, job.local_bundle_zip)
        finally:
            cleanup_remote_bundle(runner, logger, job.remote_bundle_zip)

        if args.dry_run:
            logger.info("EXTRACT", f"[DRY-RUN] 解压 {job.local_bundle_zip} -> {job.local_extract_dir}")
            result["status"] = "dry_run"
            result["elapsed_s"] = round(time.monotonic() - job_t0, 2)
            return result

        logger.info("EXTRACT", f"📂 正在解压到本地目录: {job.local_extract_dir} ...")
        extracted_count, md_path = safe_extract_zip(job.local_bundle_zip, job.local_extract_dir, logger=logger)
        if not args.keep_zip and job.local_bundle_zip.exists():
            job.local_bundle_zip.unlink()
            logger.debug("EXTRACT", f"已清理本地临时压缩包: {job.local_bundle_zip}")

        img_total = 0
        images_dir = job.local_extract_dir / "images"
        if images_dir.is_dir():
            img_total = sum(1 for p in images_dir.rglob("*") if p.is_file())

        result["status"] = "success"
        result["elapsed_s"] = round(time.monotonic() - job_t0, 2)
        result["extracted_files"] = extracted_count
        result["markdown_path"] = str(md_path) if md_path is not None else None
        result["image_count"] = img_total

        logger.info("JOB", f"\n🎉 任务 `{job.job_name}` 全部完成！(耗时 {result['elapsed_s']:.1f}s)")
        logger.info("JOB", f"   📁 本地目录: {job.local_extract_dir}（共解压 {extracted_count} 个文件）")
        if md_path is not None:
            logger.info("JOB", f"   📄 Markdown: {md_path}")
        if images_dir.is_dir():
            logger.info("JOB", f"   🖼️ 图片目录: {images_dir}（{img_total} 张图片）")
        return result
    except BaseException as exc:
        result["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        result["elapsed_s"] = round(time.monotonic() - job_t0, 2)
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise


def log_run_metadata(logger: RunLogger, args: argparse.Namespace, argv: list[str]) -> None:
    cell_info: dict[str, dict[str, Any]] = {}
    for p in (CELL1_PATH, CELL2_PATH, CELL3_PATH, CELL4_PATH):
        cell_info[p.name] = {
            "path": str(p),
            "exists": p.exists(),
            "size_bytes": p.stat().st_size if p.exists() else 0,
        }
    meta = {
        "started_at": logger.started_dt.isoformat(timespec="seconds"),
        "pid": os.getpid(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cwd": os.getcwd(),
        "script": str(Path(__file__).resolve()),
        "argv": argv,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "cell_scripts": cell_info,
    }
    logger.json_block("INFO", "INIT", "运行环境与启动参数", meta)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_ocr.py",
        description="通过 Google Colab CLI 自动挂载模型、执行 MinerU 4.0 OCR Pipeline 并下载合并结果到本地。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "pdfs",
        nargs="*",
        help="Google Drive 内的 PDF 文件路径或目录路径（目录仅扫描当前目录下所有 PDF 并逐个 OCR；留空则进入交互输入）。",
    )

    session_group = parser.add_argument_group("Colab 会话与硬件")
    session_group.add_argument(
        "-s", "--session",
        default=os.environ.get("COLAB_SESSION", DEFAULT_SESSION),
        help=f"Colab 会话名（默认: {DEFAULT_SESSION}）",
    )
    session_group.add_argument(
        "--gpu",
        default=os.environ.get("COLAB_GPU", DEFAULT_GPU),
        help=f"新建会话时的 GPU 类型，支持 T4/L4/A100/H100/G4/none（默认: {DEFAULT_GPU}）",
    )
    session_group.add_argument(
        "--gpu-retries",
        type=int,
        default=int(os.environ.get("COLAB_GPU_RETRIES", str(DEFAULT_GPU_RETRIES))),
        help=f"抢占同一 GPU 失败时的最大尝试次数（默认: {DEFAULT_GPU_RETRIES}）",
    )
    session_group.add_argument(
        "--gpu-retry-delay",
        type=float,
        default=float(os.environ.get("COLAB_GPU_RETRY_DELAY", str(DEFAULT_GPU_RETRY_DELAY))),
        help=f"两次抢卡尝试之间的等待秒数（默认: {DEFAULT_GPU_RETRY_DELAY:g}）",
    )
    session_group.add_argument(
        "--gpu-fallback",
        default=os.environ.get("COLAB_GPU_FALLBACK", ""),
        help="可选的自动备选 GPU 顺序（逗号分隔，如 `T4,A100`）；未指定或全部用尽后会展示支持列表并询问是否更换",
    )
    session_group.add_argument(
        "--exec-retries",
        type=int,
        default=int(os.environ.get("COLAB_EXEC_RETRIES", str(DEFAULT_EXEC_RETRIES))),
        help=f"colab exec 遇到 WebSocket 瞬时断连时的最大尝试次数（默认: {DEFAULT_EXEC_RETRIES}）",
    )
    session_group.add_argument(
        "--exec-retry-delay",
        type=float,
        default=float(os.environ.get("COLAB_EXEC_RETRY_DELAY", str(DEFAULT_EXEC_RETRY_DELAY))),
        help=f"WebSocket 断连后自动重连重试前的等待秒数（默认: {DEFAULT_EXEC_RETRY_DELAY:g}）",
    )
    session_group.add_argument(
        "--high-mem",
        action="store_true",
        help="新建会话时申请大内存运行时",
    )
    session_group.add_argument(
        "--stop",
        action="store_true",
        help="任务完成后自动 colab stop 释放 GPU（不传 PDF 时单独执行则直接关闭会话）",
    )
    session_group.add_argument(
        "--force-setup",
        action="store_true",
        help="强制重新执行 Cell1.py 和 Cell2.py",
    )
    session_group.add_argument(
        "--colab-bin",
        default=os.environ.get("COLAB_BIN", "colab"),
        help="colab CLI 命令名或绝对路径（默认: colab 或环境变量 COLAB_BIN）",
    )

    path_group = parser.add_argument_group("路径与输出")
    path_group.add_argument(
        "-o", "--local-out",
        type=Path,
        default=DEFAULT_LOCAL_OUT,
        help=f"本地输出根目录，每个 PDF 会解压到 <local-out>/<任务名>/（默认: {DEFAULT_LOCAL_OUT}）",
    )
    path_group.add_argument(
        "--drive-mount",
        default=os.environ.get("DRIVE_MOUNT_POINT", DEFAULT_DRIVE_MOUNT),
        help=f"Google Drive 挂载点（默认: {DEFAULT_DRIVE_MOUNT}）",
    )
    path_group.add_argument(
        "--drive-root",
        default=os.environ.get("DRIVE_ROOT", DEFAULT_DRIVE_ROOT),
        help=f"补全相对文件名时使用的云盘根目录（默认: {DEFAULT_DRIVE_ROOT}）",
    )
    path_group.add_argument(
        "--drive-work-root",
        default=os.environ.get("DRIVE_WORK_ROOT", DEFAULT_DRIVE_WORK_ROOT),
        help=f"云盘中间批次 ZIP 与合并目录的根目录（默认: {DEFAULT_DRIVE_WORK_ROOT}）",
    )
    path_group.add_argument(
        "--drive-models-dir",
        default=os.environ.get("DRIVE_MODELS_DIR", DEFAULT_DRIVE_MODELS_DIR),
        help=f"云盘 MinerU 模型目录（默认: {DEFAULT_DRIVE_MODELS_DIR}）",
    )
    path_group.add_argument(
        "--local-models-dir",
        default=os.environ.get("LOCAL_MODELS_DIR", DEFAULT_LOCAL_MODELS_DIR),
        help=f"Colab 本地高速盘模型目录（默认: {DEFAULT_LOCAL_MODELS_DIR}）",
    )
    path_group.add_argument(
        "--env-state-file",
        default=os.environ.get("MINERU_ENV_STATE_FILE", DEFAULT_ENV_STATE_FILE),
        help=f"Cell2 环境状态契约文件路径（默认: {DEFAULT_ENV_STATE_FILE}）",
    )
    path_group.add_argument(
        "--name",
        default=None,
        help="自定义单文件任务名（默认取 PDF 文件名去后缀；仅单 PDF 时可用）",
    )
    path_group.add_argument(
        "--keep-zip",
        action="store_true",
        help="本地解压后保留下载的合并 .zip 包",
    )

    ocr_group = parser.add_argument_group("OCR 参数 (Cell3.py)")
    ocr_group.add_argument(
        "--batch-size",
        type=int,
        default=192,
        help="每批解析页数（默认: 192）",
    )
    ocr_group.add_argument(
        "--tier",
        choices=("standard", "advanced"),
        default="advanced",
        help="MinerU 解析档位（默认: advanced）",
    )
    ocr_group.add_argument(
        "--ocr-mode",
        choices=("ocr", "auto", "txt"),
        default="ocr",
        help="OCR 模式（默认: ocr）",
    )
    ocr_group.add_argument(
        "--total-pages",
        type=int,
        default=0,
        help="手动指定总页数（默认 0 表示自动探测；仅单 PDF 时可用）",
    )
    ocr_group.add_argument(
        "--no-disable-cudnn",
        action="store_true",
        help="不启用 Cell2 的隔离 cuDNN 禁用 Hook（默认启用）",
    )
    ocr_group.add_argument(
        "--skip-merge",
        action="store_true",
        help="仅执行到 Cell3 分批 OCR，跳过 Cell4 合并与本地下载",
    )
    ocr_group.add_argument(
        "--download-only",
        action="store_true",
        help="跳过 Cell3，直接执行 Cell4 合并并打包下载已有结果",
    )

    log_group = parser.add_argument_group("日志选项")
    log_group.add_argument(
        "--log-dir",
        type=Path,
        default=Path(os.environ.get("MINERU_LOG_DIR", str(DEFAULT_LOG_DIR))),
        help=f"日志文件输出目录，不存在会自动创建（默认: {DEFAULT_LOG_DIR}）",
    )
    log_group.add_argument(
        "--no-log",
        action="store_true",
        help="禁用本地日志文件写入（默认开启）",
    )
    log_group.add_argument(
        "--verbose-remote",
        action="store_true",
        help="不过滤云端 vLLM/transformers 等冗长 INFO/Warning 输出（默认自动过滤以保持控制台与日志清爽）",
    )

    misc_group = parser.add_argument_group("辅助选项")
    misc_group.add_argument(
        "--list-drive",
        nargs="?",
        const="",
        default=None,
        metavar="SUBDIR",
        help="列出 Google Drive 指定目录下的 PDF 文件并退出（不填 SUBDIR 则列 --drive-root）",
    )
    misc_group.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印执行计划与 colab 命令，不实际执行",
    )

    args = parser.parse_args(argv)
    if args.gpu_retries <= 0:
        parser.error("--gpu-retries 必须为正整数")
    if args.gpu_retry_delay < 0:
        parser.error("--gpu-retry-delay 不能为负数")
    if args.exec_retries <= 0:
        parser.error("--exec-retries 必须为正整数")
    if args.exec_retry_delay < 0:
        parser.error("--exec-retry-delay 不能为负数")
    if args.batch_size <= 0:
        parser.error("--batch-size 必须为正整数")
    if args.total_pages < 0:
        parser.error("--total-pages 不能为负数")
    if args.total_pages > 0 and len(args.pdfs) > 1:
        parser.error("--total-pages 仅支持在单 PDF 任务时指定")
    return args


def main(argv: list[str] | None = None) -> int:
    run_t0 = time.monotonic()
    raw_argv = list(sys.argv if argv is None else ["run_ocr.py", *argv])
    args = parse_args(argv)

    stop_only = args.stop and not args.pdfs and args.list_drive is None
    initial_tag = build_log_tag(
        args.pdfs,
        custom_name=args.name,
        stop_only=stop_only,
        list_drive=args.list_drive is not None,
    )
    logger = RunLogger(
        log_dir=args.log_dir,
        session=args.session,
        tag=initial_tag,
        dry_run=args.dry_run,
        enabled=not args.no_log,
    )
    if logger.log_path is not None:
        logger.info("LOG", f"📝 日志文件: {logger.log_path}")
    log_run_metadata(logger, args, raw_argv)

    gpu_fallback_list = [g.strip() for g in re.split(r"[,，\s]+", args.gpu_fallback) if g.strip()]
    runner = ColabRunner(
        colab_bin=args.colab_bin,
        session=args.session,
        gpu=args.gpu,
        logger=logger,
        high_mem=args.high_mem,
        gpu_retries=args.gpu_retries,
        gpu_retry_delay=args.gpu_retry_delay,
        gpu_fallback=gpu_fallback_list,
        exec_retries=args.exec_retries,
        exec_retry_delay=args.exec_retry_delay,
        filter_remote_noise=not args.verbose_remote,
        dry_run=args.dry_run,
    )

    job_summaries: list[dict[str, Any]] = []
    exit_code = 0
    final_status = "success"
    final_error: str | None = None

    try:
        runner.verify_cli_available()

        # 单独传 --stop 且未传 PDF 和 --list-drive：直接关闭会话
        if stop_only:
            runner.stop_session()
            return 0

        # --list-drive：列出云盘 PDF 并退出
        if args.list_drive is not None:
            target_dir = (
                resolve_drive_pdf_path(args.list_drive, args.drive_mount, args.drive_root)
                if args.list_drive
                else args.drive_root
            )
            ensure_environment_ready(
                runner,
                logger,
                drive_mount=args.drive_mount,
                drive_models_dir=args.drive_models_dir,
                local_models_dir=args.local_models_dir,
                env_state_file=args.env_state_file,
                disable_cudnn=not args.no_disable_cudnn,
                force_setup=args.force_setup,
                need_mineru=False,
            )
            pdfs = list_drive_pdfs(runner, logger, target_dir)
            if not pdfs:
                logger.warn("LIST_DRIVE", f"⚠️ 目录 {target_dir} 下未找到 PDF 文件。")
            else:
                logger.info("LIST_DRIVE", f"\n📋 {target_dir} 下的 PDF 文件 ({len(pdfs)} 个):")
                for idx, item in enumerate(pdfs, start=1):
                    logger.info("LIST_DRIVE", f"  [{idx}] {item['rel']} ({format_bytes(item['size'])})")
            if args.stop:
                runner.stop_session()
            return 0

        raw_inputs = list(args.pdfs)
        if not raw_inputs:
            raw_inputs = prompt_interactive_inputs(
                runner,
                logger,
                drive_mount=args.drive_mount,
                drive_root=args.drive_root,
                drive_models_dir=args.drive_models_dir,
                local_models_dir=args.local_models_dir,
                env_state_file=args.env_state_file,
                disable_cudnn=not args.no_disable_cudnn,
                force_setup=args.force_setup,
            )
            if not raw_inputs:
                final_status = "cancelled"
                return 0
            new_tag = build_log_tag(raw_inputs, custom_name=args.name)
            logger.rename_tag(new_tag)
            if logger.log_path is not None:
                logger.info("LOG", f"📝 日志文件已更新: {logger.log_path}")

        need_mineru = not args.download_only
        try:
            env_state = ensure_session_and_drive_ready(
                runner,
                logger,
                drive_mount=args.drive_mount,
                local_models_dir=args.local_models_dir,
                env_state_file=args.env_state_file,
            )

            resolved_pdf_paths = resolve_and_verify_remote_inputs(
                runner,
                logger,
                raw_inputs,
                drive_mount=args.drive_mount,
                drive_root=args.drive_root,
                download_only=args.download_only,
            )
            if args.total_pages > 0 and len(resolved_pdf_paths) > 1:
                raise PipelineError("--total-pages 仅支持单 PDF 任务。")

            jobs = build_jobs(
                raw_inputs=resolved_pdf_paths,
                drive_mount=args.drive_mount,
                drive_root=args.drive_root,
                drive_work_root=args.drive_work_root,
                local_out_root=args.local_out,
                custom_name=args.name,
            )
            logger.json_block(
                "INFO",
                "JOB",
                f"已生成 {len(jobs)} 个任务计划",
                [{k: str(v) if isinstance(v, Path) else v for k, v in asdict(j).items()} for j in jobs],
            )

            if need_mineru:
                ensure_mineru_ready(
                    runner,
                    logger,
                    env_state,
                    drive_mount=args.drive_mount,
                    drive_models_dir=args.drive_models_dir,
                    local_models_dir=args.local_models_dir,
                    env_state_file=args.env_state_file,
                    disable_cudnn=not args.no_disable_cudnn,
                    force_setup=args.force_setup,
                )

            for idx, job in enumerate(jobs, start=1):
                if len(jobs) > 1:
                    logger.info("JOB", f"\n📚 正在处理第 {idx}/{len(jobs)} 个文件...")
                job_res = run_single_job(runner, logger, job, args=args)
                job_summaries.append(job_res)
        finally:
            if args.stop and (runner.session_active or args.dry_run):
                runner.stop_session()

        if not args.stop:
            logger.info(
                "SESSION",
                f"\n💡 会话 `{args.session}` 保持运行以便复用；如需释放 GPU 请执行:\n"
                f"   python3 {Path(__file__).name} -s {args.session} --stop",
            )
        return 0

    except PipelineError as exc:
        exit_code = 1
        final_status = "failed"
        final_error = str(exc)
        logger.exception("ERROR", exc)
        err_text = str(exc)
        prefix = "" if err_text.lstrip().startswith("❌") else "❌ "
        logger.error("ERROR", f"\n{prefix}{err_text}")
        return 1
    except KeyboardInterrupt as exc:
        exit_code = 130
        final_status = "interrupted"
        final_error = "KeyboardInterrupt"
        logger.exception("INTERRUPT", exc)
        logger.error(
            "INTERRUPT",
            "\n⚠️ 检测到用户中断（已完成的批次 ZIP 已安全保存在 Google Drive，下次运行可自动断点续传）。",
        )
        return 130
    except Exception as exc:
        exit_code = 1
        final_status = "failed"
        final_error = f"{type(exc).__name__}: {exc}"
        logger.exception("UNHANDLED", exc)
        logger.error("UNHANDLED", f"\n❌ 未预期的运行异常 ({type(exc).__name__}): {exc}")
        return 1
    finally:
        summary = {
            "status": final_status,
            "exit_code": exit_code,
            "total_elapsed_s": round(time.monotonic() - run_t0, 2),
            "requested_gpu": runner.requested_gpu,
            "active_gpu": runner.gpu,
            "gpu_attempts": runner.gpu_attempts,
            "exec_disconnect_retries": runner.exec_disconnect_retries,
            "log_file": str(logger.log_path) if logger.log_path is not None else None,
            "jobs": job_summaries,
            "error": final_error,
        }
        logger.json_block("INFO", "SUMMARY", "本次运行汇总", summary)
        if logger.log_path is not None:
            print(f"📝 完整日志已保存: {logger.log_path}", flush=True)
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
