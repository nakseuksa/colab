#!/usr/bin/env python3
"""Qwen3-TTS 有声书本地 Colab CLI 调度脚本（仅依赖 Python 标准库）。

功能:
1. 自动复用已有 Colab 会话；若会话不存在则新建 GPU 运行时（默认 L4，支持自动重试与 --gpu-fallback）、
   挂载 Google Drive，并按需执行 Cell1.py（安装 qwen-tts / sox / ffmpeg / faster-whisper 并探测 GPU 档案）。
2. 支持单本 .txt / .md / .epub、分章文件夹，以及 Google Drive 书籍目录批量队列，也支持无参数交互浏览云盘与音色库。
3. 支持双音色（--voice 主讲 + --secondary-voice 标题/引用）、严格 Rolling ICL + 锁定声纹 + 两级质检与增量断点续传。
4. 支持 --preview（约 2 分钟涵盖标题+正文+引用的试听预览并自动拉回本地）、--chapters 局部合成与 --rerun-chapter 单章重做。
5. 成品分章 .m4a 与整书 .m4b 默认安全保留在 Google Drive，本地自动拉回轻量日志与质检报告，按需传 --download / --download-all 拉回音频。

示例:
    # 交互式浏览云盘书籍与音色库
    python3 run_tts.py

    # 列出 Google Drive 上的音色库 / 待转书籍
    python3 run_tts.py --list-voices
    python3 run_tts.py --list-drive books/

    # 先试听前约 2 分钟（双音色 + 清洗对照稿自动拉回本地）
    python3 run_tts.py books/人类简史.epub --voice chenwen --secondary-voice zhixing --preview

    # 制作完整有声书（默认 L4，断点续传，成品留在 Drive，完成后自动释放 GPU）
    python3 run_tts.py books/人类简史.epub --voice chenwen --secondary-voice zhixing --stop

    # 仅重做第 12 章并重新无损封装 .m4b
    python3 run_tts.py books/人类简史.epub --voice chenwen --secondary-voice zhixing --rerun-chapter 12

    # 将已生成的整书 .m4b 拉回本地
    python3 run_tts.py books/人类简史.epub --download-only --download

    # 单独关闭会话释放 GPU
    python3 run_tts.py --stop
"""

from __future__ import annotations

import argparse
import base64
import codecs
import datetime
import hashlib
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
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, TextIO

SCRIPT_DIR = Path(__file__).resolve().parent
CELL1_PATH = SCRIPT_DIR / "Cell1.py"
CELL2_PATH = SCRIPT_DIR / "Cell2.py"
CELL3_PATH = SCRIPT_DIR / "Cell3.py"
CELL4_PATH = SCRIPT_DIR / "Cell4.py"

DEFAULT_SESSION = "qwen3tts"
DEFAULT_GPU = "L4"
DEFAULT_GPU_RETRIES = 3
DEFAULT_GPU_RETRY_DELAY = 10.0
DEFAULT_EXEC_RETRIES = 3
DEFAULT_EXEC_RETRY_DELAY = 5.0
DEFAULT_HANG_GRACE_SECONDS = 5.0
DEFAULT_COLAB_REQUEST_TIMEOUT = 15
DEFAULT_POLL_INTERVAL = 15.0
DEFAULT_POLL_MAX_INTERVAL = 30.0
DEFAULT_POLL_MAX_FAILURES = 12
BG_REMOTE_ROOT = "/tmp/qwen3_tts_bg"
BG_POLL_MAX_CHUNK_BYTES = 131072
LOCAL_TIMEOUT_TAG = "[run_tts] LocalTimeoutError:"

DEFAULT_DRIVE_MOUNT = "/content/drive"
DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive"
DEFAULT_DRIVE_WORK_ROOT = "/content/drive/MyDrive/qwen3_tts_jobs"
DEFAULT_DRIVE_VOICES_DIR = "/content/drive/MyDrive/qwen3_tts_voices"
DEFAULT_ENV_STATE_FILE = "/content/qwen3_tts_env.json"
DEFAULT_HF_CACHE_DIR = "/content/hf_cache"
DEFAULT_LOCAL_WORK_ROOT = "/content/qwen3_tts_work"
DEFAULT_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
DEFAULT_LOCAL_OUT = Path("./tts_outputs")
DEFAULT_LOG_DIR = SCRIPT_DIR / "log"
DEFAULT_ENV_FILE = SCRIPT_DIR / ".env"

SENSITIVE_ENV_KEYS = frozenset({"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"})

BOOK_EXTS = (".txt", ".md", ".markdown", ".epub")
TEXT_EXTS = (".txt", ".md", ".markdown")
CHAPTER_FILENAME_HINT_RE = re.compile(
    r"^(?:\d{1,4}[_\-\s.]|第\s*[零一二三四五六七八九十百千万两〇\d]+\s*[章卷篇回节]|ch(?:apter)?[_\-\s]*\d+)",
    re.IGNORECASE,
)

COLAB_SUPPORTED_GPUS: list[tuple[str, str]] = [
    ("T4", "NVIDIA Tesla T4 (15 GB, 自动降级 FP16 + SDPA，算力消耗低)"),
    ("L4", "NVIDIA L4 (22.5 GB, 原生 BF16，性价比均衡，默认)"),
    ("A100", "NVIDIA A100 (40/80 GB, 高并发跨链 Batch，50万字最快主力)"),
    ("H100", "NVIDIA H100 (80 GB, 旗舰算力，大 Batch 极速推理)"),
    ("G4", "NVIDIA G4 (RTX PRO / Blackwell 架构)"),
]

PROBE_MARKER = "__QWEN_TTS_PROBE__:"
DRIVE_CHECK_MARKER = "__QWEN_TTS_DRIVE_CHECK__:"
CHECK_INPUT_MARKER = "__QWEN_TTS_INPUT_CHECK__:"
LIST_BOOKS_MARKER = "__QWEN_TTS_BOOK_LIST__:"
LIST_VOICES_MARKER = "__QWEN_TTS_VOICE_LIST__:"
RESULT_MARKER = "__QWEN_TTS_RESULT__:"
BUNDLE_MARKER = "__QWEN_TTS_BUNDLE__:"
BG_LAUNCH_MARKER = "__QWEN_TTS_BG_LAUNCH__:"
BG_POLL_MARKER = "__QWEN_TTS_BG_POLL__:"
BG_STOP_MARKER = "__QWEN_TTS_BG_STOP__:"

ALL_MARKERS = (
    PROBE_MARKER,
    DRIVE_CHECK_MARKER,
    CHECK_INPUT_MARKER,
    LIST_BOOKS_MARKER,
    LIST_VOICES_MARKER,
    RESULT_MARKER,
    BUNDLE_MARKER,
    BG_LAUNCH_MARKER,
    BG_POLL_MARKER,
    BG_STOP_MARKER,
)

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
IPYTHON_TRACEBACK_RE = re.compile(
    r"-{20,}\s*([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Exit|Interrupt|Warning)?)\s+Traceback \(most recent call last\)"
)
NOISY_REMOTE_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\[?transformers\]\s+", re.IGNORECASE),
    re.compile(r"^(?:Warning:\s+You are sending unauthenticated requests to the HF Hub|WARNING:huggingface_hub\.)"),
    re.compile(r"^Fetching \d+ files:\s+\d+%\|"),
    re.compile(r"^\[rank\d+\]:[IW]\d{4}\s+\d{2}:\d{2}:\d{2}"),
)
PYTHON_WARNING_LINE_RE = re.compile(
    r"^.+:\d+:\s*(?:UserWarning|DeprecationWarning|FutureWarning|PendingDeprecationWarning):\s+"
)


class PipelineError(RuntimeError):
    """Pipeline 运行错误（用于向用户输出简洁清晰的失败原因）。"""


@dataclass
class TtsJob:
    raw_input: str
    remote_input_path: str
    is_chapter_dir: bool
    job_name: str
    remote_job_dir: str
    local_out_dir: Path


class RemoteNoiseFilter:
    """过滤云端 HuggingFace / transformers / Python Warning 刷屏，保留进度、质检与错误。"""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.suppressed_count = 0
        self._expect_warning_context = False

    def should_suppress(self, raw_line: str) -> bool:
        if not self.enabled:
            return False
        clean = ANSI_ESCAPE_RE.sub("", raw_line).rstrip("\r\n")
        stripped = clean.strip()

        if self._expect_warning_context:
            self._expect_warning_context = False
            if clean.startswith("  ") and stripped:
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


def mask_secret_value(value: str) -> str:
    """对敏感凭据做脱敏展示，避免泄露到日志、终端或错误信息中。"""
    if not value:
        return ""
    if value.startswith("hf_") and len(value) > 6:
        return f"hf_***(len={len(value)})"
    return f"***(len={len(value)})"


def redact_env_dict(env_vars: dict[str, str]) -> dict[str, str]:
    return {
        k: (mask_secret_value(v) if k.upper() in SENSITIVE_ENV_KEYS and v else v)
        for k, v in env_vars.items()
    }


def _unescape_dotenv_double_quoted(text: str) -> str:
    escape_map = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}
    return re.sub(r"\\(.)", lambda m: escape_map.get(m.group(1), m.group(0)), text)


def parse_dotenv_file(path: Path) -> dict[str, str]:
    """纯标准库 .env 文件解析器（支持注释、export 前缀、单双引号与行尾注释）。"""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") and len(line) > 7:
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not key or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
            continue
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            quote = val[0]
            inner = val[1:-1]
            val = _unescape_dotenv_double_quoted(inner) if quote == '"' else inner
        elif val and val[0] in ("'", '"'):
            quote = val[0]
            end_idx = -1
            idx = 1
            while idx < len(val):
                if quote == '"' and val[idx] == "\\" and idx + 1 < len(val):
                    idx += 2
                    continue
                if val[idx] == quote:
                    end_idx = idx
                    break
                idx += 1
            if end_idx != -1:
                inner = val[1:end_idx]
                val = _unescape_dotenv_double_quoted(inner) if quote == '"' else inner
        else:
            val = re.split(r"\s+#", val, maxsplit=1)[0].strip()
        values[key] = val
    return values


def resolve_hf_token(env_file: Path | None = None) -> tuple[str, str]:
    """解析本地 HF_TOKEN，返回 (token, source_desc)。

    优先级:
    - 显式指定 --env-file 时：先读该 .env 文件（不存在则报错），再回退系统环境变量。
    - 默认模式：系统环境变量 (HF_TOKEN / HUGGING_FACE_HUB_TOKEN) > 当前目录 .env > 脚本目录 .env。
    """
    token_keys = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")

    if env_file is not None:
        resolved = env_file.expanduser()
        if not resolved.is_file():
            raise PipelineError(f"指定的 .env 文件不存在: {resolved}")
        parsed = parse_dotenv_file(resolved)
        for key in token_keys:
            val = parsed.get(key, "").strip()
            if val:
                return val, f"dotenv:{resolved} ({key})"

    for key in token_keys:
        val = os.environ.get(key, "").strip()
        if val:
            return val, f"env:{key}"

    if env_file is None:
        candidates: list[Path] = []
        seen: set[Path] = set()
        for cand in (Path.cwd() / ".env", DEFAULT_ENV_FILE):
            try:
                norm = cand.resolve()
            except OSError:
                norm = cand
            if norm not in seen:
                seen.add(norm)
                candidates.append(cand)
        for cand in candidates:
            if not cand.is_file():
                continue
            parsed = parse_dotenv_file(cand)
            for key in token_keys:
                val = parsed.get(key, "").strip()
                if val:
                    return val, f"dotenv:{cand} ({key})"

    return "", "none"


def format_cmd(cmd: list[str], *, redact: bool = True) -> str:
    if not redact:
        return " ".join(shlex.quote(part) for part in cmd)
    safe_parts: list[str] = []
    expect_env_pair = False
    for part in cmd:
        if expect_env_pair:
            expect_env_pair = False
            if "=" in part:
                k, v = part.split("=", 1)
                if k.upper() in SENSITIVE_ENV_KEYS and v:
                    part = f"{k}={mask_secret_value(v)}"
            safe_parts.append(shlex.quote(part))
            continue
        if part == "--env":
            expect_env_pair = True
            safe_parts.append(shlex.quote(part))
            continue
        if part.startswith("--env=") and "=" in part[6:]:
            k, v = part[6:].split("=", 1)
            if k.upper() in SENSITIVE_ENV_KEYS and v:
                part = f"--env={k}={mask_secret_value(v)}"
        safe_parts.append(shlex.quote(part))
    return " ".join(safe_parts)


def format_bytes(num_bytes: int) -> str:
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def natural_sort_key(name: str) -> tuple[list[int | str], str]:
    parts = [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", name)]
    return parts, name


def sanitize_job_name(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name.strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned or "audiobook"


def sanitize_log_token(token: str, max_len: int = 48) -> str:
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
    list_voices: bool = False,
    preview: bool = False,
) -> str:
    if stop_only:
        return "stop"
    if list_voices:
        return "list_voices"
    if list_drive:
        return "list_drive"
    if not raw_inputs:
        return "interactive"
    if custom_name:
        base = sanitize_log_token(custom_name)
    else:
        first_raw = raw_inputs[0].strip().strip('"').strip("'").rstrip("/")
        first_stem = PurePosixPath(first_raw).stem or first_raw
        first_token = sanitize_log_token(first_stem, max_len=36)
        base = first_token if len(raw_inputs) == 1 else f"{first_token}_etc{len(raw_inputs)}"
    return f"{base}_preview" if preview else base


def resolve_drive_path(raw: str, drive_mount: str, drive_root: str) -> str:
    """将用户输入补全为 Google Drive 绝对路径。"""
    cleaned = raw.strip().strip('"').strip("'")
    if not cleaned:
        return posixpath.normpath(drive_root)
    if cleaned.startswith("/"):
        return posixpath.normpath(cleaned)
    if cleaned.startswith("MyDrive/") or cleaned == "MyDrive":
        return posixpath.normpath(posixpath.join(drive_mount, cleaned))
    return posixpath.normpath(posixpath.join(drive_root, cleaned))


def extract_marker_json(text: str, marker: str) -> dict[str, Any] | None:
    for line in reversed(text.splitlines()):
        clean = ANSI_ESCAPE_RE.sub("", line).strip()
        if clean.startswith(marker):
            payload = clean[len(marker) :].strip()
            try:
                data = json.loads(payload)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                continue
    return None


def looks_like_chapter_folder(text_files: list[str], has_epub: bool) -> bool:
    """启发式判断目录是“单本书的分章文件夹”还是“多本独立书籍目录”。"""
    if has_epub or not text_files:
        return False
    matched = sum(1 for name in text_files if CHAPTER_FILENAME_HINT_RE.match(name))
    return matched >= max(1, int(len(text_files) * 0.6))


class RunLogger:
    """全链路结构化日志记录器（控制台保持清爽，log/ 落盘完整命令与远程输出，维护 latest.log 软链）。"""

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
        self._secrets: list[tuple[str, str]] = []

        if self.enabled:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.log_path = self._allocate_path(self.tag_token)
            self._open_file(self.log_path)
            self._update_latest_symlink()
            self._write_raw("=" * 80 + "\n")
            self._write_raw("QWEN3-TTS AUDIOBOOK PIPELINE RUN LOG\n")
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
        if not self.enabled or self.log_path is None:
            return
        new_token = sanitize_log_token(new_tag, max_len=48)
        if new_token == self.tag_token:
            return
        old_path = self.log_path
        new_path = self._allocate_path(new_token)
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

    def register_secret(self, secret: str) -> None:
        """注册需要全局脱敏的密钥字符串，防止意外写入日志或控制台。"""
        if not secret or len(secret) < 8:
            return
        masked = mask_secret_value(secret)
        with self._lock:
            if all(s != secret for s, _ in self._secrets):
                self._secrets.append((secret, masked))

    def _scrub(self, text: str) -> str:
        if not self._secrets or not text:
            return text
        out = text
        for secret, masked in self._secrets:
            if secret in out:
                out = out.replace(secret, masked)
        return out

    def _now_str(self) -> str:
        now = datetime.datetime.now()
        return now.strftime("%Y-%m-%d %H:%M:%S.") + f"{now.microsecond // 1000:03d}"

    def _write_raw(self, text: str) -> None:
        safe_text = self._scrub(text)
        with self._lock:
            if self._fp is not None:
                self._fp.write(safe_text)
                self._fp.flush()

    def log(
        self,
        level: str,
        stage: str,
        message: str,
        *,
        console: bool = False,
        stream: TextIO | None = None,
    ) -> None:
        safe_msg = self._scrub(message)
        if self.enabled and self._fp is not None:
            ts = self._now_str()
            lines = safe_msg.splitlines() or [""]
            buf = "".join(f"{ts} [{level:<5}] [{stage}] {line}\n" for line in lines)
            self._write_raw(buf)
        if console:
            print(safe_msg, file=(sys.stdout if stream is None else stream), flush=True)

    def info(self, stage: str, message: str, *, console: bool = True) -> None:
        self.log("INFO", stage, message, console=console)

    def warn(self, stage: str, message: str, *, console: bool = True) -> None:
        self.log("WARN", stage, message, console=console, stream=sys.stderr)

    def error(self, stage: str, message: str, *, console: bool = True) -> None:
        self.log("ERROR", stage, message, console=console, stream=sys.stderr)

    def debug(self, stage: str, message: str) -> None:
        self.log("DEBUG", stage, message, console=False)

    def remote_line(self, stage: str, raw_line: str) -> None:
        if self.enabled and self._fp is not None:
            clean = ANSI_ESCAPE_RE.sub("", raw_line).rstrip("\r\n")
            self._write_raw(f"{self._now_str()} [REMOT] [{stage}] {clean}\n")

    def json_block(self, level: str, stage: str, title: str, data: Any) -> None:
        formatted = json.dumps(data, ensure_ascii=False, indent=2)
        self.log(level, stage, f"{title}:\n{formatted}", console=False)

    def exception(self, stage: str, exc: BaseException) -> None:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        self.log("ERROR", stage, f"Exception traceback:\n{tb.rstrip()}", console=False)

    def close(self) -> None:
        with self._lock:
            if self._fp is not None:
                self._fp.flush()
                self._fp.close()
                self._fp = None


class ColabRunner:
    """封装 google-colab-cli 调用，内置 GPU 抢卡重试/备选切换、Drive 挂检与 WebSocket 断连自愈。"""

    def __init__(
        self,
        *,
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
        request_timeout: int = DEFAULT_COLAB_REQUEST_TIMEOUT,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        poll_max_failures: int = DEFAULT_POLL_MAX_FAILURES,
        foreground_exec: bool = False,
        bg_remote_root: str = BG_REMOTE_ROOT,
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
        self.hang_grace_seconds = max(1.0, hang_grace_seconds)
        self.request_timeout = max(1, int(request_timeout))
        self.poll_interval = max(0.5, float(poll_interval))
        self.poll_max_failures = max(1, int(poll_max_failures))
        self.foreground_exec = bool(foreground_exec)
        self.bg_remote_root = bg_remote_root
        self.filter_remote_noise = filter_remote_noise
        self.dry_run = dry_run
        self.session_active = False
        self.gpu_attempts: list[dict[str, Any]] = []
        self.exec_disconnect_retries: list[dict[str, Any]] = []

    def verify_cli_available(self) -> None:
        if self.dry_run:
            return
        if os.path.sep in self.colab_bin:
            if not (Path(self.colab_bin).is_file() and os.access(self.colab_bin, os.X_OK)):
                raise PipelineError(f"指定的 colab 可执行文件不可用: {self.colab_bin}")
            return
        if shutil.which(self.colab_bin) is None:
            raise PipelineError(
                f"未在 PATH 中找到 `{self.colab_bin}` 命令。\n"
                "请先安装 google-colab-cli（例如: `uv tool install google-colab-cli`），"
                "或通过 `--colab-bin /path/to/colab` 指定路径。"
            )

    @classmethod
    def _detect_ipython_exception(cls, text: str) -> str | None:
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
        return "RuntimeError: Connection was lost." in ANSI_ESCAPE_RE.sub("", line)

    @classmethod
    def _classify_transient_exec_error(cls, text: str) -> str | None:
        clean = ANSI_ESCAPE_RE.sub("", text)
        if not clean.strip():
            return None
        if cls._detect_ipython_exception(clean) is not None:
            return None
        if cls._is_auth_error(clean):
            return None

        collapsed = re.sub(r"\s+", " ", clean)
        if LOCAL_TIMEOUT_TAG in clean or "LocalTimeoutError:" in collapsed:
            return "本地等待超时 (Colab 内核繁忙或代理无响应)"

        if "appears to be lost (404/401)" in collapsed or re.search(
            r"\b(?:401|403|404)\s+(?:Client Error|Unauthorized|Forbidden|Not Found)\b",
            collapsed,
            re.IGNORECASE,
        ):
            return None

        if "RuntimeError: Connection was lost." in collapsed or (
            "Connection was lost." in collapsed
            and ("colab_cli" in collapsed or "jupyter_kernel_client" in collapsed)
        ):
            return "WebSocket 建连超时/瞬断 (Connection was lost)"

        if re.search(
            r"TimeoutError:\s*Timeout waiting for (?:output|reply)\b"
            r"|no message from the kernel for\s+\d+(?:\.\d+)?s",
            collapsed,
        ):
            return "Colab 内核响应超时 (TimeoutError)"

        if re.search(
            r"\b(?:ReadTimeout|ReadTimeoutError|ConnectTimeout|ConnectTimeoutError)\b"
            r"|Read timed out\.|Connect timed out\.",
            collapsed,
        ):
            return "Colab 代理请求超时 (ReadTimeout/ConnectTimeout)"

        if re.search(
            r"\b(?:WebSocketConnectionClosedException|WebSocketTimeoutException|WebSocketProxyException)\b",
            collapsed,
        ):
            return "WebSocket 连接异常"

        if re.search(
            r"\b(?:RemoteDisconnected|ConnectionResetError|ConnectionAbortedError|ChunkedEncodingError|ProtocolError|ProxyError|SSLEOFError)\b"
            r"|requests\.exceptions\.ConnectionError"
            r"|(?<!\w)(?:ConnectionError|SSLError):\s*HTTPSConnectionPool",
            collapsed,
        ):
            return "Colab 代理连接中断 (ConnectionError)"

        if re.search(
            r"\b(?:502|503|504)\s+(?:Server Error|Bad Gateway|Service Unavailable|Gateway Timeout)\b",
            collapsed,
            re.IGNORECASE,
        ) or (
            ("colab_cli" in collapsed or "r.colab.dev" in collapsed)
            and re.search(r"\b(?:Bad Gateway|Service Unavailable|Gateway Timeout)\b", collapsed, re.IGNORECASE)
        ):
            return "Colab 代理临时网关错误 (502/503/504)"

        return None

    @classmethod
    def _is_connection_lost_output(cls, text: str) -> bool:
        return cls._classify_transient_exec_error(text) is not None

    def _subprocess_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["REQUEST_TIMEOUT"] = str(self.request_timeout)
        return env

    def _startup_overhead_timeout(self, *, extra: float = 15.0) -> float:
        """为 colab-cli 底层建连（含最多 2 轮 HTTP ReadTimeout 重试+退避 + WS 握手）预留本地宽限。"""
        return max(45.0, float(self.request_timeout) * 3.0 + extra)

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
        clean = ANSI_ESCAPE_RE.sub("", text)
        lines = [line.strip() for line in clean.splitlines() if line.strip()]
        if not lines:
            return "(无错误输出)"
        rich_end_idx = -1
        for idx, line in enumerate(lines):
            if line.startswith("╰") and line.endswith("╯"):
                rich_end_idx = idx
        if rich_end_idx != -1 and rich_end_idx + 1 < len(lines):
            return re.sub(r"\s+", " ", " ".join(lines[rich_end_idx + 1 :])).strip()
        filtered = [
            line
            for line in lines
            if not line.startswith(("Traceback (most recent call last):", "╭", "│", "╰"))
            and not re.match(r'^File ".*", line \d+', line)
            and not (set(line) <= {"^", "~", "-", "─"})
        ]
        return filtered[-1] if filtered else lines[-1]

    @staticmethod
    def _terminate_process(proc: subprocess.Popen[str]) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except Exception:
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
        local_timeout: float | None = None,
        quiet_debug: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [self.colab_bin, *args]
        cmd_str = format_cmd(cmd)
        if self.dry_run:
            self.logger.info(stage, f"[DRY-RUN] {cmd_str}")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        timeout_desc = f" local_timeout={local_timeout:g}s" if (local_timeout is not None and local_timeout > 0) else ""
        start_log = f"CMD_START capture={capture} request_timeout={self.request_timeout}s{timeout_desc} cmd={cmd_str}"
        if not quiet_debug:
            self.logger.debug(stage, start_log)
        sub_env = self._subprocess_env()
        t0 = time.monotonic()
        if capture and not hang_watchdog and not (local_timeout is not None and local_timeout > 0):
            proc = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, check=False, env=sub_env)
            elapsed = time.monotonic() - t0
            if not quiet_debug or proc.returncode != 0:
                if quiet_debug:
                    self.logger.debug(stage, start_log)
                self.logger.debug(stage, f"CMD_END rc={proc.returncode} elapsed={elapsed:.2f}s")
            if proc.stdout and (not quiet_debug or proc.returncode != 0):
                self.logger.debug(stage, f"CMD_STDOUT:\n{proc.stdout.rstrip()}")
            if proc.stderr and (not quiet_debug or proc.returncode != 0):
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
            env=sub_env,
        )
        assert proc_stream.stdout is not None

        lines: list[str] = []
        noise_filter = RemoteNoiseFilter(enabled=(not capture and self.filter_remote_noise))
        hang_timer: threading.Timer | None = None
        timeout_timer: threading.Timer | None = None
        timed_out = threading.Event()
        stdin_thread: threading.Thread | None = None

        def _kill_if_hung() -> None:
            if proc_stream.poll() is None:
                self.logger.warn(
                    stage,
                    f"⚠️ 检测到 colab 子进程在 Connection was lost 后挂起超过 {self.hang_grace_seconds:g}s，自动终止残留进程...",
                    console=not quiet_debug,
                )
                self._terminate_process(proc_stream)

        def _kill_if_timed_out() -> None:
            if proc_stream.poll() is None:
                timed_out.set()
                self.logger.warn(
                    stage,
                    f"⏱️ 命令超过本地超时上限 ({local_timeout:g}s) 仍无完成响应，正在终止当前 colab 子进程...",
                    console=not quiet_debug,
                )
                self._terminate_process(proc_stream)

        if local_timeout is not None and local_timeout > 0:
            timeout_timer = threading.Timer(local_timeout, _kill_if_timed_out)
            timeout_timer.daemon = True
            timeout_timer.start()

        if stdin_text is not None and proc_stream.stdin is not None:
            def _feed_stdin() -> None:
                assert proc_stream.stdin is not None
                try:
                    proc_stream.stdin.write(stdin_text)
                except (BrokenPipeError, OSError):
                    pass
                finally:
                    try:
                        proc_stream.stdin.close()
                    except OSError:
                        pass

            stdin_thread = threading.Thread(target=_feed_stdin, daemon=True)
            stdin_thread.start()

        try:
            for line in proc_stream.stdout:
                lines.append(line)
                if not capture:
                    if not noise_filter.should_suppress(line):
                        self.logger.remote_line(stage, line)
                        if not line.startswith(ALL_MARKERS):
                            print(line, end="", flush=True)
                if hang_watchdog and hang_timer is None and self._is_connection_lost_line(line):
                    hang_timer = threading.Timer(self.hang_grace_seconds, _kill_if_hung)
                    hang_timer.daemon = True
                    hang_timer.start()
            returncode = proc_stream.wait()
        finally:
            if hang_timer is not None:
                hang_timer.cancel()
            if timeout_timer is not None:
                timeout_timer.cancel()
            if proc_stream.poll() is None:
                self._terminate_process(proc_stream)
            if stdin_thread is not None:
                stdin_thread.join(timeout=1.0)

        if timed_out.is_set():
            returncode = 124
            lines.append(f"\n{LOCAL_TIMEOUT_TAG} colab command exceeded {local_timeout:g}s\n")

        elapsed = time.monotonic() - t0
        combined = "".join(lines)
        has_issue = returncode != 0 or self._detect_ipython_exception(combined) is not None
        if not quiet_debug or has_issue:
            if quiet_debug:
                self.logger.debug(stage, start_log)
            self.logger.debug(stage, f"CMD_END rc={returncode} elapsed={elapsed:.2f}s lines={len(lines)}")
        if capture and combined.strip() and has_issue:
            self.logger.debug(stage, f"CMD_OUTPUT:\n{ANSI_ESCAPE_RE.sub('', combined).rstrip()}")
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
        local_timeout: float | None = None,
        quiet_debug: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        max_attempts = self.exec_retries if (retry_on_disconnect and not self.dry_run) else 1
        last_res: subprocess.CompletedProcess[str] | None = None

        for attempt in range(1, max_attempts + 1):
            if attempt > 1:
                self.logger.info(
                    stage,
                    f"🔄 正在发起第 {attempt}/{max_attempts} 次重连重试...",
                )
            t0 = time.monotonic()
            res = self._run_stream(
                args,
                stage=stage,
                stdin_text=stdin_text,
                capture=capture,
                check=False,
                hang_watchdog=True,
                local_timeout=local_timeout,
                quiet_debug=(quiet_debug and attempt == 1),
            )
            last_res = res
            combined = f"{res.stdout}\n{res.stderr}"
            remote_exc = self._detect_ipython_exception(combined) if not self.dry_run else None

            if res.returncode == 0 and remote_exc is None:
                if attempt > 1:
                    self.logger.info(stage, f"✅ Colab 通信重连后执行成功（第 {attempt}/{max_attempts} 次尝试）。")
                return res

            if res.returncode == 0 and remote_exc is not None:
                last_res = subprocess.CompletedProcess(res.args, 1, res.stdout, res.stderr)
                break

            transient_reason = self._classify_transient_exec_error(combined) if retry_on_disconnect else None
            if transient_reason is not None:
                self.exec_disconnect_retries.append(
                    {
                        "stage": stage,
                        "attempt": attempt,
                        "elapsed_s": round(time.monotonic() - t0, 2),
                        "reason": transient_reason,
                    }
                )
                if attempt < max_attempts:
                    self.logger.warn(
                        stage,
                        f"⚠️ 检测到 Colab 通信瞬断/超时 [{transient_reason}] (第 {attempt}/{max_attempts} 次)，"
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
        local_timeout: float | None = None,
        quiet_debug: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        args = ["exec", "-s", self.session, "--timeout", str(timeout)]
        for k, v in (env_vars or {}).items():
            args.extend(["--env", f"{k}={v}"])
        effective_local_timeout = local_timeout
        if effective_local_timeout is None and timeout > 0:
            effective_local_timeout = float(timeout) + self._startup_overhead_timeout(extra=15.0)
        return self._run_exec_with_retry(
            args,
            stage=stage,
            stdin_text=code,
            capture=capture,
            check=check,
            retry_on_disconnect=retry_on_disconnect,
            local_timeout=effective_local_timeout,
            quiet_debug=quiet_debug,
        )

    @staticmethod
    def _build_bg_launch_code(
        *,
        bg_remote_root: str,
        slot_name: str,
        launch_id: str,
        fingerprint: str,
        stage: str,
        script_name: str,
        script_z64: str,
        env_z64: str,
    ) -> str:
        wrapper_src = (
            "import json, os, signal, subprocess, sys, time\n"
            "from pathlib import Path\n"
            "\n"
            "run_dir = Path(sys.argv[1])\n"
            "work_cwd = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else os.getcwd()\n"
            "script_path = run_dir / 'script.py'\n"
            "log_path = run_dir / 'output.log'\n"
            "exit_path = run_dir / 'exit_code.json'\n"
            "child_pid_path = run_dir / 'child.pid'\n"
            "\n"
            "child_ref = [None]\n"
            "terminated = [False]\n"
            "\n"
            "def _on_term(signum, frame):\n"
            "    terminated[0] = True\n"
            "    p = child_ref[0]\n"
            "    if p is not None and p.poll() is None:\n"
            "        try:\n"
            "            p.terminate()\n"
            "        except OSError:\n"
            "            pass\n"
            "\n"
            "signal.signal(signal.SIGTERM, _on_term)\n"
            "\n"
            "rc = 1\n"
            "child_pid = 0\n"
            "try:\n"
            "    with log_path.open('ab', buffering=0) as log_fp:\n"
            "        proc = subprocess.Popen(\n"
            "            [sys.executable, '-u', str(script_path)],\n"
            "            stdin=subprocess.DEVNULL,\n"
            "            stdout=log_fp,\n"
            "            stderr=subprocess.STDOUT,\n"
            "            cwd=work_cwd,\n"
            "            env=os.environ.copy(),\n"
            "        )\n"
            "        child_ref[0] = proc\n"
            "        child_pid = proc.pid\n"
            "        try:\n"
            "            child_pid_path.write_text(str(child_pid), encoding='utf-8')\n"
            "        except OSError:\n"
            "            pass\n"
            "        rc = proc.wait()\n"
            "except BaseException as exc:\n"
            "    try:\n"
            "        with log_path.open('a', encoding='utf-8') as err_fp:\n"
            "            err_fp.write(f'\\n[qwen3_tts_bg_wrapper] fatal error: {type(exc).__name__}: {exc}\\n')\n"
            "    except OSError:\n"
            "        pass\n"
            "    rc = 1\n"
            "finally:\n"
            "    payload = {\n"
            "        'returncode': int(rc),\n"
            "        'child_pid': int(child_pid),\n"
            "        'wrapper_pid': os.getpid(),\n"
            "        'terminated': bool(terminated[0]),\n"
            "        'finished_at': time.time(),\n"
            "    }\n"
            "    tmp = exit_path.with_suffix('.json.tmp')\n"
            "    try:\n"
            "        tmp.write_text(json.dumps(payload), encoding='utf-8')\n"
            "        tmp.replace(exit_path)\n"
            "    except OSError:\n"
            "        pass\n"
        )
        return (
            "def _qwen3_tts_bg_launch():\n"
            "    import base64, json, os, shutil, signal, subprocess, sys, time, zlib\n"
            "    from pathlib import Path\n"
            "\n"
            f"    bg_root = Path({bg_remote_root!r})\n"
            f"    slot_dir = bg_root / {slot_name!r}\n"
            "    runs_dir = slot_dir / 'runs'\n"
            "    meta_path = slot_dir / 'meta.json'\n"
            f"    launch_id = {launch_id!r}\n"
            f"    fingerprint = {fingerprint!r}\n"
            f"    stage = {stage!r}\n"
            f"    script_name = {script_name!r}\n"
            f"    script_z64 = {script_z64!r}\n"
            f"    env_z64 = {env_z64!r}\n"
            f"    wrapper_src = {wrapper_src!r}\n"
            "\n"
            "    def _is_alive(pid, token=''):\n"
            "        if not pid or pid <= 0:\n"
            "            return False\n"
            "        try:\n"
            "            os.kill(pid, 0)\n"
            "        except ProcessLookupError:\n"
            "            return False\n"
            "        except PermissionError:\n"
            "            return True\n"
            "        except OSError:\n"
            "            return False\n"
            "        try:\n"
            "            st = Path(f'/proc/{pid}/status').read_text(encoding='utf-8', errors='ignore')\n"
            "            for ln in st.splitlines():\n"
            "                if ln.startswith('State:'):\n"
            "                    if ln.split(':', 1)[1].strip()[:1] in ('Z', 'X'):\n"
            "                        return False\n"
            "                    break\n"
            "        except OSError:\n"
            "            pass\n"
            "        if token:\n"
            "            try:\n"
            "                cmd = Path(f'/proc/{pid}/cmdline').read_bytes().decode('utf-8', errors='ignore')\n"
            "                if token not in cmd:\n"
            "                    return False\n"
            "            except OSError:\n"
            "                pass\n"
            "        return True\n"
            "\n"
            "    def _stop_pgid(pid, pgid, token, grace=5.0):\n"
            "        if not _is_alive(pid, token):\n"
            "            return False\n"
            "        for sig in (signal.SIGTERM, signal.SIGKILL):\n"
            "            try:\n"
            "                if pgid and pgid > 0:\n"
            "                    os.killpg(pgid, sig)\n"
            "                else:\n"
            "                    os.kill(pid, sig)\n"
            "            except ProcessLookupError:\n"
            "                return True\n"
            "            except OSError:\n"
            "                try:\n"
            "                    os.kill(pid, sig)\n"
            "                except OSError:\n"
            "                    pass\n"
            "            deadline = time.monotonic() + (grace if sig == signal.SIGTERM else 1.5)\n"
            "            while time.monotonic() < deadline:\n"
            "                if not _is_alive(pid, token):\n"
            "                    return True\n"
            "                time.sleep(0.15)\n"
            "        return not _is_alive(pid, token)\n"
            "\n"
            "    def _reattach_offset(lp, tail_bytes=8192):\n"
            "        if not lp.is_file():\n"
            "            return 0, 0\n"
            "        sz = lp.stat().st_size\n"
            "        if sz <= tail_bytes * 2:\n"
            "            return 0, sz\n"
            "        start = max(0, sz - tail_bytes)\n"
            "        with lp.open('rb') as fp:\n"
            "            fp.seek(start)\n"
            "            buf = fp.read(min(4096, sz - start))\n"
            "        nl = buf.find(b'\\n')\n"
            "        if nl != -1 and start + nl + 1 < sz:\n"
            "            return start + nl + 1, sz\n"
            "        return start, sz\n"
            "\n"
            "    work_cwd = '/content'\n"
            "    try:\n"
            "        os.makedirs(work_cwd, exist_ok=True)\n"
            "    except OSError:\n"
            "        work_cwd = os.getcwd()\n"
            "    runs_dir.mkdir(parents=True, exist_ok=True)\n"
            "    existing = None\n"
            "    if meta_path.is_file():\n"
            "        try:\n"
            "            existing = json.loads(meta_path.read_text(encoding='utf-8'))\n"
            "        except Exception:\n"
            "            existing = None\n"
            "\n"
            "    stopped_prev_pid = 0\n"
            "    if isinstance(existing, dict):\n"
            "        ex_lid = str(existing.get('launch_id', ''))\n"
            "        ex_fp = str(existing.get('fingerprint', ''))\n"
            "        ex_pid = int(existing.get('pid', 0) or 0)\n"
            "        ex_pgid = int(existing.get('pgid', ex_pid) or ex_pid)\n"
            "        ex_run_dir = Path(str(existing.get('run_dir', '')))\n"
            "        ex_log = ex_run_dir / 'output.log'\n"
            "        ex_exit = ex_run_dir / 'exit_code.json'\n"
            "        ex_alive = _is_alive(ex_pid, ex_lid) and not ex_exit.is_file()\n"
            "        if ex_lid == launch_id and ex_run_dir.is_dir():\n"
            "            sz = ex_log.stat().st_size if ex_log.is_file() else 0\n"
            "            out = {\n"
            "                'action': 'attached_same_launch',\n"
            "                'launch_id': ex_lid,\n"
            "                'pid': ex_pid,\n"
            "                'pgid': ex_pgid,\n"
            "                'run_dir': str(ex_run_dir),\n"
            "                'start_offset': 0,\n"
            "                'log_size': sz,\n"
            "                'stopped_prev_pid': 0,\n"
            "            }\n"
            f"            print({BG_LAUNCH_MARKER!r} + json.dumps(out, ensure_ascii=False), flush=True)\n"
            "            return\n"
            "        if ex_fp == fingerprint and ex_alive and ex_run_dir.is_dir():\n"
            "            start_off, sz = _reattach_offset(ex_log)\n"
            "            out = {\n"
            "                'action': 'reattached',\n"
            "                'launch_id': ex_lid,\n"
            "                'pid': ex_pid,\n"
            "                'pgid': ex_pgid,\n"
            "                'run_dir': str(ex_run_dir),\n"
            "                'start_offset': start_off,\n"
            "                'log_size': sz,\n"
            "                'stopped_prev_pid': 0,\n"
            "            }\n"
            f"            print({BG_LAUNCH_MARKER!r} + json.dumps(out, ensure_ascii=False), flush=True)\n"
            "            return\n"
            "        if ex_alive:\n"
            "            _stop_pgid(ex_pid, ex_pgid, ex_lid, grace=5.0)\n"
            "            stopped_prev_pid = ex_pid\n"
            "\n"
            "    run_dir = runs_dir / launch_id\n"
            "    run_dir.mkdir(parents=True, exist_ok=True)\n"
            "    script_path = run_dir / 'script.py'\n"
            "    wrapper_path = run_dir / 'wrapper.py'\n"
            "    log_path = run_dir / 'output.log'\n"
            "    exit_path = run_dir / 'exit_code.json'\n"
            "    script_path.write_bytes(zlib.decompress(base64.b64decode(script_z64)))\n"
            "    wrapper_path.write_text(wrapper_src, encoding='utf-8')\n"
            "    log_path.touch(exist_ok=True)\n"
            "\n"
            "    extra_env = json.loads(zlib.decompress(base64.b64decode(env_z64)).decode('utf-8'))\n"
            "    child_env = os.environ.copy()\n"
            "    for k, v in extra_env.items():\n"
            "        child_env[str(k)] = str(v)\n"
            "    child_env['PYTHONUNBUFFERED'] = '1'\n"
            "    child_env.setdefault('PYTHONIOENCODING', 'utf-8')\n"
            "\n"
            "    spawner_code = (\n"
            "        'import os, subprocess, sys\\n'\n"
            "        'p = subprocess.Popen([sys.executable, \"-u\", sys.argv[1], sys.argv[2], sys.argv[3]], '\n"
            "        'stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, '\n"
            "        'cwd=sys.argv[3], env=os.environ.copy(), start_new_session=True, close_fds=True)\\n'\n"
            "        'print(p.pid, flush=True)\\n'\n"
            "    )\n"
            "    sp = subprocess.run(\n"
            "        [sys.executable, '-c', spawner_code, str(wrapper_path), str(run_dir), work_cwd],\n"
            "        capture_output=True,\n"
            "        text=True,\n"
            "        env=child_env,\n"
            "        check=True,\n"
            "    )\n"
            "    wrapper_pid = int(sp.stdout.strip().splitlines()[-1])\n"
            "    meta = {\n"
            "        'launch_id': launch_id,\n"
            "        'fingerprint': fingerprint,\n"
            "        'stage': stage,\n"
            "        'script_name': script_name,\n"
            "        'pid': wrapper_pid,\n"
            "        'pgid': wrapper_pid,\n"
            "        'run_dir': str(run_dir),\n"
            "        'log_path': str(log_path),\n"
            "        'exit_path': str(exit_path),\n"
            "        'started_at': time.time(),\n"
            "    }\n"
            "    tmp_meta = meta_path.with_suffix('.json.tmp')\n"
            "    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')\n"
            "    tmp_meta.replace(meta_path)\n"
            "\n"
            "    try:\n"
            "        old_runs = sorted(\n"
            "            [d for d in runs_dir.iterdir() if d.is_dir() and d.name != launch_id],\n"
            "            key=lambda d: d.stat().st_mtime,\n"
            "            reverse=True,\n"
            "        )\n"
            "        for stale in old_runs[5:]:\n"
            "            shutil.rmtree(stale, ignore_errors=True)\n"
            "    except Exception:\n"
            "        pass\n"
            "\n"
            "    out = {\n"
            "        'action': 'started',\n"
            "        'launch_id': launch_id,\n"
            "        'pid': wrapper_pid,\n"
            "        'pgid': wrapper_pid,\n"
            "        'run_dir': str(run_dir),\n"
            "        'start_offset': 0,\n"
            "        'log_size': 0,\n"
            "        'stopped_prev_pid': stopped_prev_pid,\n"
            "    }\n"
            f"    print({BG_LAUNCH_MARKER!r} + json.dumps(out, ensure_ascii=False), flush=True)\n"
            "\n"
            "_qwen3_tts_bg_launch()\n"
        )

    @staticmethod
    def _build_bg_poll_code(
        *,
        run_dir: str,
        pid: int,
        launch_id: str,
        offset: int,
        max_bytes: int = BG_POLL_MAX_CHUNK_BYTES,
    ) -> str:
        return (
            "def _qwen3_tts_bg_poll():\n"
            "    import base64, json, os, time\n"
            "    from pathlib import Path\n"
            "\n"
            f"    run_dir = Path({run_dir!r})\n"
            "    log_path = run_dir / 'output.log'\n"
            "    exit_path = run_dir / 'exit_code.json'\n"
            f"    pid = {int(pid)!r}\n"
            f"    token = {launch_id!r}\n"
            f"    offset = {int(offset)!r}\n"
            f"    max_bytes = {int(max_bytes)!r}\n"
            "\n"
            "    def _is_alive(p, tok):\n"
            "        if not p or p <= 0:\n"
            "            return False\n"
            "        try:\n"
            "            os.kill(p, 0)\n"
            "        except ProcessLookupError:\n"
            "            return False\n"
            "        except PermissionError:\n"
            "            return True\n"
            "        except OSError:\n"
            "            return False\n"
            "        try:\n"
            "            st = Path(f'/proc/{p}/status').read_text(encoding='utf-8', errors='ignore')\n"
            "            for ln in st.splitlines():\n"
            "                if ln.startswith('State:'):\n"
            "                    if ln.split(':', 1)[1].strip()[:1] in ('Z', 'X'):\n"
            "                        return False\n"
            "                    break\n"
            "        except OSError:\n"
            "            pass\n"
            "        if tok:\n"
            "            try:\n"
            "                cmd = Path(f'/proc/{p}/cmdline').read_bytes().decode('utf-8', errors='ignore')\n"
            "                if tok not in cmd:\n"
            "                    return False\n"
            "            except OSError:\n"
            "                pass\n"
            "        return True\n"
            "\n"
            "    def _read_exit():\n"
            "        if not exit_path.is_file():\n"
            "            return None\n"
            "        try:\n"
            "            return json.loads(exit_path.read_text(encoding='utf-8'))\n"
            "        except Exception:\n"
            "            return None\n"
            "\n"
            "    exit_info = _read_exit()\n"
            "    alive = (exit_info is None) and _is_alive(pid, token)\n"
            "    if not alive and exit_info is None:\n"
            "        time.sleep(0.15)\n"
            "        exit_info = _read_exit()\n"
            "\n"
            "    raw = b''\n"
            "    size = 0\n"
            "    new_offset = offset\n"
            "    if log_path.is_file():\n"
            "        size = log_path.stat().st_size\n"
            "        if offset < 0 or offset > size:\n"
            "            offset = size\n"
            "        with log_path.open('rb') as fp:\n"
            "            fp.seek(offset)\n"
            "            raw = fp.read(max_bytes)\n"
            "        new_offset = offset + len(raw)\n"
            "\n"
            "    has_more = size > new_offset\n"
            "    finished = (exit_info is not None) or (not alive)\n"
            "    out = {\n"
            "        'alive': alive,\n"
            "        'finished': finished,\n"
            "        'returncode': exit_info.get('returncode') if isinstance(exit_info, dict) else None,\n"
            "        'abnormal_exit': finished and (exit_info is None),\n"
            "        'offset': new_offset,\n"
            "        'log_size': size,\n"
            "        'has_more': has_more,\n"
            "        'chunk_b64': base64.b64encode(raw).decode('ascii'),\n"
            "    }\n"
            f"    print({BG_POLL_MARKER!r} + json.dumps(out, ensure_ascii=False), flush=True)\n"
            "\n"
            "_qwen3_tts_bg_poll()\n"
        )

    def _stop_remote_bg_task(
        self,
        *,
        stage: str,
        pid: int,
        pgid: int,
        launch_id: str,
    ) -> None:
        stop_code = (
            "def _qwen3_tts_bg_stop():\n"
            "    import json, os, signal, time\n"
            "    from pathlib import Path\n"
            f"    pid = {int(pid)!r}\n"
            f"    pgid = {int(pgid)!r}\n"
            f"    token = {launch_id!r}\n"
            "    def _is_alive(p, tok):\n"
            "        if not p or p <= 0:\n"
            "            return False\n"
            "        try:\n"
            "            os.kill(p, 0)\n"
            "        except ProcessLookupError:\n"
            "            return False\n"
            "        except PermissionError:\n"
            "            return True\n"
            "        except OSError:\n"
            "            return False\n"
            "        try:\n"
            "            st = Path(f'/proc/{p}/status').read_text(encoding='utf-8', errors='ignore')\n"
            "            for ln in st.splitlines():\n"
            "                if ln.startswith('State:') and ln.split(':', 1)[1].strip()[:1] in ('Z', 'X'):\n"
            "                    return False\n"
            "        except OSError:\n"
            "            pass\n"
            "        if tok:\n"
            "            try:\n"
            "                cmd = Path(f'/proc/{p}/cmdline').read_bytes().decode('utf-8', errors='ignore')\n"
            "                if tok not in cmd:\n"
            "                    return False\n"
            "            except OSError:\n"
            "                pass\n"
            "        return True\n"
            "    if not _is_alive(pid, token):\n"
            f"        print({BG_STOP_MARKER!r} + json.dumps({{'status': 'already_exited'}}), flush=True)\n"
            "        return\n"
            "    for sig, grace in ((signal.SIGTERM, 4.0), (signal.SIGKILL, 1.5)):\n"
            "        try:\n"
            "            os.killpg(pgid, sig) if pgid > 0 else os.kill(pid, sig)\n"
            "        except ProcessLookupError:\n"
            "            break\n"
            "        except OSError:\n"
            "            try:\n"
            "                os.kill(pid, sig)\n"
            "            except OSError:\n"
            "                pass\n"
            "        deadline = time.monotonic() + grace\n"
            "        while time.monotonic() < deadline:\n"
            "            if not _is_alive(pid, token):\n"
            "                break\n"
            "            time.sleep(0.15)\n"
            "        if not _is_alive(pid, token):\n"
            "            break\n"
            "    still_alive = _is_alive(pid, token)\n"
            f"    print({BG_STOP_MARKER!r} + json.dumps({{'status': 'alive' if still_alive else 'stopped'}}), flush=True)\n"
            "\n"
            "_qwen3_tts_bg_stop()\n"
        )
        res = self.exec_code(
            stop_code,
            stage=f"{stage}_STOP",
            timeout=15,
            local_timeout=max(25.0, float(self.request_timeout) + 10.0),
            capture=True,
            check=False,
            retry_on_disconnect=False,
        )
        info = extract_marker_json(f"{res.stdout}\n{res.stderr}", BG_STOP_MARKER)
        if info and info.get("status") == "stopped":
            self.logger.info(stage, f"✅ 云端后台任务 [{stage}] (PID={pid}) 已停止。")
        elif info and info.get("status") == "already_exited":
            self.logger.info(stage, f"ℹ️ 云端后台任务 [{stage}] (PID={pid}) 已结束。")
        else:
            self.logger.warn(stage, f"⚠️ 未能确认云端后台任务 [{stage}] (PID={pid}) 的停止状态。")

    def _exec_file_detached(
        self,
        script_path: Path,
        *,
        stage: str,
        env_vars: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """将长耗时脚本作为云端独立后台进程运行，本地通过短轮询增量拉取日志并自动抗断连。"""
        cmd_repr = [self.colab_bin, "exec", "-s", self.session, "--detached", "-f", str(script_path)]
        max_poll_interval = max(self.poll_interval, DEFAULT_POLL_MAX_INTERVAL)
        if self.dry_run:
            redacted = redact_env_dict(env_vars or {})
            poll_desc = (
                f"{self.poll_interval:g}s->{max_poll_interval:g}s"
                if max_poll_interval > self.poll_interval
                else f"{self.poll_interval:g}s"
            )
            self.logger.info(
                stage,
                f"[DRY-RUN] 以云端独立后台模式执行 {script_path.name} "
                f"(session={self.session}, poll={poll_desc}, env_keys={list(redacted.keys())})",
            )
            return subprocess.CompletedProcess(cmd_repr, 0, "", "")

        t0 = time.monotonic()
        script_bytes = script_path.read_bytes()
        script_sha = hashlib.sha256(script_bytes).hexdigest()
        script_z64 = base64.b64encode(zlib.compress(script_bytes, level=6)).decode("ascii")
        env_dict = dict(env_vars or {})
        env_z64 = base64.b64encode(
            zlib.compress(json.dumps(env_dict, ensure_ascii=False).encode("utf-8"), level=6)
        ).decode("ascii")
        fingerprint_src = json.dumps(
            {
                "stage": stage,
                "script_name": script_path.name,
                "script_sha": script_sha,
                "env": sorted(env_dict.items()),
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
        fingerprint = hashlib.sha256(fingerprint_src).hexdigest()[:20]
        slot_name = sanitize_log_token(stage.lower(), max_len=24)
        launch_id = f"{slot_name}_{int(time.time())}_{os.getpid()}_{fingerprint[:8]}"

        launch_code = self._build_bg_launch_code(
            bg_remote_root=self.bg_remote_root,
            slot_name=slot_name,
            launch_id=launch_id,
            fingerprint=fingerprint,
            stage=stage,
            script_name=script_path.name,
            script_z64=script_z64,
            env_z64=env_z64,
        )
        launch_res = self.exec_code(
            launch_code,
            stage=f"{stage}_LAUNCH",
            timeout=30,
            local_timeout=max(65.0, self._startup_overhead_timeout(extra=20.0)),
            capture=True,
            check=True,
            retry_on_disconnect=True,
        )
        launch_info = extract_marker_json(f"{launch_res.stdout}\n{launch_res.stderr}", BG_LAUNCH_MARKER)
        if not launch_info or not launch_info.get("run_dir"):
            raise PipelineError(
                f"无法解析云端后台任务启动状态 [{stage}]: {self._extract_concise_error(launch_res.stdout)}"
            )

        action = str(launch_info.get("action", "started"))
        active_launch_id = str(launch_info.get("launch_id", launch_id))
        active_run_dir = str(launch_info["run_dir"])
        wrapper_pid = int(launch_info.get("pid", 0) or 0)
        wrapper_pgid = int(launch_info.get("pgid", wrapper_pid) or wrapper_pid)
        offset = int(launch_info.get("start_offset", 0) or 0)
        stopped_prev_pid = int(launch_info.get("stopped_prev_pid", 0) or 0)

        if stopped_prev_pid > 0:
            self.logger.info(
                stage,
                f"🧹 检测到云端存在旧配置残留后台任务 (PID={stopped_prev_pid})，已自动终止释放资源。",
            )
        if action == "reattached":
            skip_desc = f"（略过历史 {format_bytes(offset)}，展示最近输出）" if offset > 0 else ""
            self.logger.info(
                stage,
                f"🔗 检测到云端已有同任务后台进程正在运行 (PID={wrapper_pid})，已无缝接管日志流{skip_desc}...",
            )
        elif action == "attached_same_launch":
            self.logger.info(
                stage,
                f"🔗 已接管刚刚启动的云端后台任务 (PID={wrapper_pid})，开始增量同步日志...",
            )
        else:
            self.logger.info(
                stage,
                f"🛰️ 已在 Colab 启动独立后台任务 [{stage}] (PID={wrapper_pid})，开始增量同步日志（WebSocket 瞬断将自动无感重连）...",
            )

        all_lines: list[str] = []
        noise_filter = RemoteNoiseFilter(enabled=self.filter_remote_noise)
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        pending_line = ""

        def _emit_text(text: str, *, flush_partial: bool = False) -> None:
            nonlocal pending_line
            if text:
                normalized = text.replace("\r\n", "\n").replace("\r", "\n")
                pending_line += normalized
            if "\n" in pending_line:
                parts = pending_line.split("\n")
                pending_line = parts[-1]
                for segment in parts[:-1]:
                    line = segment + "\n"
                    all_lines.append(line)
                    if not noise_filter.should_suppress(line):
                        self.logger.remote_line(stage, line)
                        if not line.startswith(ALL_MARKERS):
                            print(line, end="", flush=True)
            if flush_partial and pending_line:
                line = pending_line + "\n"
                pending_line = ""
                all_lines.append(line)
                if not noise_filter.should_suppress(line):
                    self.logger.remote_line(stage, line)
                    if not line.startswith(ALL_MARKERS):
                        print(line, end="", flush=True)

        consecutive_failures = 0
        disconnect_started_at: float | None = None
        reported_disconnect = False
        poll_count = 0
        idle_polls = 0
        has_more = False
        skip_next_poll_sleep = False
        poll_local_timeout = max(60.0, self._startup_overhead_timeout(extra=15.0))

        try:
            while True:
                if skip_next_poll_sleep:
                    skip_next_poll_sleep = False
                elif poll_count > 0 and not has_more:
                    if poll_count == 1:
                        sleep_s = min(1.5, self.poll_interval)
                    else:
                        sleep_s = min(max_poll_interval, self.poll_interval * (1.5 ** idle_polls))
                    if sleep_s > 0:
                        time.sleep(sleep_s)

                poll_count += 1
                poll_t0 = time.monotonic()
                poll_code = self._build_bg_poll_code(
                    run_dir=active_run_dir,
                    pid=wrapper_pid,
                    launch_id=active_launch_id,
                    offset=offset,
                )
                res = self.exec_code(
                    poll_code,
                    stage=f"{stage}_POLL",
                    timeout=20,
                    local_timeout=poll_local_timeout,
                    capture=True,
                    check=False,
                    retry_on_disconnect=False,
                    quiet_debug=(consecutive_failures == 0),
                )
                combined = f"{res.stdout}\n{res.stderr}"
                poll_info = extract_marker_json(combined, BG_POLL_MARKER) if res.returncode == 0 else None

                if res.returncode == 0 and poll_info is not None:
                    if consecutive_failures > 0:
                        down_s = time.monotonic() - (disconnect_started_at or poll_t0)
                        if reported_disconnect:
                            self.logger.info(
                                stage,
                                f"✅ 已重新连上云端后台任务（累计中断 {down_s:.1f}s），继续同步实时日志。",
                            )
                        else:
                            self.logger.info(
                                stage,
                                f"✅ 偶发轮询抖动已静默恢复（累计中断 {down_s:.1f}s）。",
                                console=False,
                            )
                        consecutive_failures = 0
                        disconnect_started_at = None
                        reported_disconnect = False

                    got_output = False
                    chunk_b64 = str(poll_info.get("chunk_b64") or "")
                    if chunk_b64:
                        raw_bytes = base64.b64decode(chunk_b64)
                        if raw_bytes:
                            got_output = True
                            _emit_text(decoder.decode(raw_bytes, final=False))
                    offset = int(poll_info.get("offset", offset))
                    has_more = bool(poll_info.get("has_more"))
                    if got_output or has_more:
                        idle_polls = 0
                    elif poll_count >= 3:
                        idle_polls = min(idle_polls + 1, 8)

                    if poll_info.get("finished") and not has_more:
                        _emit_text(decoder.decode(b"", final=True), flush_partial=True)
                        elapsed = time.monotonic() - t0
                        rc_val = poll_info.get("returncode")
                        if poll_info.get("abnormal_exit") or rc_val is None:
                            self.logger.debug(
                                stage,
                                f"BG_END abnormal=True elapsed={elapsed:.2f}s polls={poll_count} lines={len(all_lines)}",
                            )
                            raise PipelineError(
                                f"云端后台任务 [{stage}] 异常退出（未写入退出码，可能触发内存 OOM 或被系统终止）。"
                            )
                        returncode = int(rc_val)
                        self.logger.debug(
                            stage,
                            f"BG_END rc={returncode} elapsed={elapsed:.2f}s polls={poll_count} lines={len(all_lines)}",
                        )
                        combined_out = "".join(all_lines)
                        if returncode != 0:
                            detail = self._extract_concise_error(combined_out)
                            raise PipelineError(
                                f"远程后台任务失败 [{stage}] (exit={returncode}, 耗时 {elapsed:.1f}s): "
                                f"{script_path.name}\n{detail}"
                            )
                        return subprocess.CompletedProcess(cmd_repr, 0, combined_out, "")
                    continue

                # 轮询失败分类处理
                if self._is_auth_error(combined):
                    raise PipelineError(f"Colab CLI 认证异常:\n{self._extract_concise_error(combined)}")

                transient_reason = self._classify_transient_exec_error(combined)
                if transient_reason is None and res.returncode == 0 and poll_info is None:
                    transient_reason = "后台状态响应缺失或截断"

                if transient_reason is None:
                    raise PipelineError(
                        f"Colab 会话 `{self.session}` 在云端后台任务 [{stage}] 运行期间已断开或失效: "
                        f"{self._extract_concise_error(combined)}\n"
                        "已完成的章节 .m4a 与最新增量检查点已安全保存在 Google Drive，重新执行命令将自动新建会话并断点续传。"
                    )

                consecutive_failures += 1
                if disconnect_started_at is None:
                    disconnect_started_at = time.monotonic()
                self.exec_disconnect_retries.append(
                    {
                        "stage": f"{stage}_POLL",
                        "attempt": consecutive_failures,
                        "elapsed_s": round(time.monotonic() - poll_t0, 2),
                        "reason": transient_reason,
                    }
                )
                if consecutive_failures >= self.poll_max_failures:
                    raise PipelineError(
                        f"云端后台任务 [{stage}] 进度拉取连续失败 {consecutive_failures} 次 ({transient_reason})。\n"
                        "云端后台进程可能仍在继续执行，网络恢复后重新运行相同命令将自动重连并无缝接管日志。"
                    )

                base_delay = self.exec_retry_delay if self.exec_retry_delay > 0 else 1.0
                delay = min(30.0, base_delay * consecutive_failures)
                if consecutive_failures == 1:
                    self.logger.warn(
                        stage,
                        f"⚠️ 检测到 Colab 轮询偶发抖动/超时 [{transient_reason}] "
                        f"(云端后台任务仍在运行，第 1/{self.poll_max_failures} 次，{delay:g}s 后静默重连)...",
                        console=False,
                    )
                    time.sleep(delay)
                else:
                    reported_disconnect = True
                    self.logger.warn(
                        stage,
                        f"⚠️ 检测到 Colab 通信瞬断/超时 [{transient_reason}] "
                        f"(云端后台任务仍在运行，连续第 {consecutive_failures}/{self.poll_max_failures} 次)，"
                        f"{delay:g}s 后自动重连拉取进度...",
                    )
                    time.sleep(delay)
                    self.logger.info(
                        stage,
                        f"🔄 正在发起第 {consecutive_failures + 1} 次重连拉取云端进度...",
                    )
                skip_next_poll_sleep = True
        except KeyboardInterrupt:
            self.logger.warn(
                stage,
                f"\n🛑 收到中断信号，正在通知云端停止后台任务 [{stage}] (PID={wrapper_pid})...",
            )
            try:
                self._stop_remote_bg_task(
                    stage=stage,
                    pid=wrapper_pid,
                    pgid=wrapper_pgid,
                    launch_id=active_launch_id,
                )
            except KeyboardInterrupt:
                self.logger.warn(
                    stage,
                    "⚠️ 再次收到中断信号，已跳过等待云端停止确认（若未传 --stop，云端任务可能仍在后台运行）。",
                )
            except Exception as stop_exc:
                self.logger.warn(stage, f"⚠️ 通知云端停止后台任务失败（不影响本地退出）: {stop_exc}")
            raise

    def exec_file(
        self,
        script_path: Path,
        *,
        stage: str,
        timeout: int = 0,
        env_vars: dict[str, str] | None = None,
        retry_on_disconnect: bool = True,
        detached: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        if not script_path.exists():
            raise PipelineError(f"找不到 Pipeline 脚本: {script_path}")
        if env_vars:
            self.logger.json_block(
                "DEBUG",
                stage,
                f"传递给 {script_path.name} 的环境变量",
                redact_env_dict(env_vars),
            )
        if detached and not self.foreground_exec:
            return self._exec_file_detached(script_path, stage=stage, env_vars=env_vars)
        args = ["exec", "-s", self.session, "--timeout", str(timeout)]
        for k, v in (env_vars or {}).items():
            args.extend(["--env", f"{k}={v}"])
        args.extend(["-f", str(script_path)])
        return self._run_exec_with_retry(
            args,
            stage=stage,
            capture=False,
            check=True,
            retry_on_disconnect=retry_on_disconnect,
        )

    def _prompt_gpu_switch(self, failed_gpus: set[str]) -> str | None:
        lines = [
            f"\n❌ GPU `{self.gpu}` 连续尝试 {self.gpu_retries} 次仍未抢到。",
            "\n📋 Colab CLI 支持的 GPU 列表:",
        ]
        failed_upper = {g.upper() for g in failed_gpus}
        for idx, (gpu_name, desc) in enumerate(COLAB_SUPPORTED_GPUS, start=1):
            tags: list[str] = []
            if gpu_name.upper() == self.gpu.upper():
                tags.append("当前")
            if gpu_name.upper() in failed_upper:
                tags.append("已失败")
            tag_str = f"  [{' / '.join(tags)}]" if tags else ""
            lines.append(f"  [{idx}] {gpu_name:<5} - {desc}{tag_str}")
        self.logger.warn("SESSION_NEW", "\n".join(lines))

        prompt = (
            f"\n是否更换 GPU 继续尝试？请输入编号(1-{len(COLAB_SUPPORTED_GPUS)})或 GPU 名称 "
            f"（输入 r 继续重试 {self.gpu}，直接回车或输入 q 退出）: "
        )
        while True:
            try:
                choice = input(prompt).strip()
            except EOFError:
                return None
            if not choice or choice.lower() in ("n", "no", "q", "quit", "exit"):
                return None
            if choice.lower() in ("r", "retry"):
                return self.gpu
            if choice.isdigit():
                idx = int(choice)
                if 1 <= idx <= len(COLAB_SUPPORTED_GPUS):
                    return COLAB_SUPPORTED_GPUS[idx - 1][0]
                continue
            return choice

    def new_session(self) -> None:
        if self.dry_run:
            args = ["new", "-s", self.session]
            if self.gpu and self.gpu.lower() != "none":
                args.extend(["--gpu", self.gpu])
            if self.high_mem:
                args.append("--high-mem")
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

            last_err = ""
            for attempt in range(1, self.gpu_retries + 1):
                self.logger.info(
                    "SESSION",
                    f"🚀 正在创建 Colab 会话 `{self.session}` (GPU={cur_gpu}，第 {attempt}/{self.gpu_retries} 次尝试)...",
                )
                t0 = time.monotonic()
                res = self._run_stream(args, stage="SESSION_NEW", capture=True, check=False)
                elapsed = round(time.monotonic() - t0, 2)
                combined = f"{res.stdout}\n{res.stderr}".strip()
                last_err = self._extract_concise_error(combined) if res.returncode != 0 else ""
                self.gpu_attempts.append(
                    {"gpu": cur_gpu, "attempt": attempt, "rc": res.returncode, "elapsed_s": elapsed, "err": last_err}
                )
                if res.returncode == 0:
                    self.logger.info("SESSION", f"✅ Colab 会话 `{self.session}` 创建成功 (GPU={cur_gpu}, 耗时 {elapsed:.1f}s)")
                    self.session_active = True
                    return
                if self._is_auth_error(combined):
                    raise PipelineError(f"Colab CLI 认证异常，请先登录认证: {last_err}")
                if self._is_invalid_gpu_error(combined):
                    self.logger.warn("SESSION_NEW", f"⚠️ 不识别 GPU `{cur_gpu}`: {last_err}")
                    break
                self.logger.warn(
                    "SESSION_NEW",
                    f"⚠️ 申请 GPU={cur_gpu} 失败 ({attempt}/{self.gpu_retries}): {last_err}",
                )
                if attempt < self.gpu_retries and self.gpu_retry_delay > 0:
                    time.sleep(self.gpu_retry_delay)

            failed_gpus.add(cur_gpu)
            next_fb = None
            while fallback_queue:
                cand = fallback_queue.pop(0)
                if cand.upper() not in {g.upper() for g in failed_gpus}:
                    next_fb = cand
                    break
            if next_fb is not None:
                self.logger.info("SESSION_NEW", f"🔄 自动切换备选 GPU: {cur_gpu} -> {next_fb}")
                self.gpu = next_fb
                continue

            next_gpu = self._prompt_gpu_switch(failed_gpus)
            if next_gpu is None:
                raise PipelineError(f"未能抢到可用 GPU（已尝试: {', '.join(sorted(failed_gpus))}），最后错误: {last_err}")
            self.gpu = next_gpu

    def _check_drive_mounted(self, drive_mount: str) -> bool:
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
            self._run_stream(args, stage="DRIVE_MOUNT", capture=False, check=True)
            return

        attempt = 0
        while True:
            attempt += 1
            self.logger.info("DRIVE", f"💾 正在挂载 Google Drive -> {drive_mount} (第 {attempt} 次)...")
            res = self._run_stream(args, stage="DRIVE_MOUNT", capture=False, check=False)
            if self._check_drive_mounted(drive_mount):
                self.logger.info("DRIVE", f"✅ Google Drive 挂载确认成功: {drive_mount}")
                time.sleep(1.0)
                return
            combined = f"{res.stdout}\n{res.stderr}"
            reason = self._detect_ipython_exception(combined) or self._extract_concise_error(combined)
            self.logger.warn("DRIVE", f"⚠️ Google Drive 挂载失败: {reason}")
            try:
                choice = input(f"会话 `{self.session}` 仍存活。按回车重试挂载，输入 q 退出: ").strip().lower()
            except EOFError:
                raise PipelineError(f"Google Drive 挂载失败 ({drive_mount}): {reason}")
            if choice in ("q", "quit", "exit", "n", "no"):
                raise PipelineError(f"Google Drive 挂载失败 ({drive_mount}): {reason}")

    def download(self, remote_path: str, local_path: Path) -> None:
        if not self.dry_run:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            if local_path.exists():
                local_path.unlink()
        args = ["download", "-s", self.session, remote_path, str(local_path)]
        self.logger.info("DOWNLOAD", f"⬇️ 正在下载 {remote_path} -> {local_path} ...")
        self._run_stream(args, stage="DOWNLOAD", capture=False, check=True)

    def stop_session(self) -> None:
        self.logger.info("SESSION", f"🛑 正在停止 Colab 会话 `{self.session}` 释放 GPU...")
        self._run_stream(
            ["stop", "-s", self.session],
            stage="SESSION_STOP",
            capture=False,
            check=False,
            local_timeout=max(45.0, float(self.request_timeout) * 2.0 + 15.0),
        )
        self.session_active = False

    def probe_session(self, drive_mount: str, env_state_file: str) -> dict[str, Any] | None:
        if self.dry_run:
            self.logger.info("PROBE", f"[DRY-RUN] 探测会话 `{self.session}` 状态")
            return None
        probe_code = (
            "import importlib, importlib.util, json, os, shutil, subprocess\n"
            "from pathlib import Path\n"
            "importlib.invalidate_caches()\n"
            f"drive_mount = {drive_mount!r}\n"
            f"env_state = Path({env_state_file!r})\n"
            f"bg_root = Path({self.bg_remote_root!r})\n"
            "gpu = ''\n"
            "try:\n"
            "    r = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], "
            "capture_output=True, text=True, timeout=5)\n"
            "    if r.returncode == 0 and r.stdout.strip():\n"
            "        gpu = r.stdout.strip().splitlines()[0]\n"
            "except Exception:\n"
            "    pass\n"
            "bg_tasks = []\n"
            "if bg_root.is_dir():\n"
            "    for slot_dir in sorted(bg_root.iterdir()):\n"
            "        meta_p = slot_dir / 'meta.json'\n"
            "        if not meta_p.is_file():\n"
            "            continue\n"
            "        try:\n"
            "            meta = json.loads(meta_p.read_text(encoding='utf-8'))\n"
            "            pid = int(meta.get('pid', 0) or 0)\n"
            "            lid = str(meta.get('launch_id', ''))\n"
            "            exit_p = Path(str(meta.get('exit_path', '')))\n"
            "            if pid > 0 and not exit_p.is_file():\n"
            "                os.kill(pid, 0)\n"
            "                st = Path(f'/proc/{pid}/status').read_text(encoding='utf-8', errors='ignore')\n"
            "                dead = any(ln.startswith('State:') and ln.split(':', 1)[1].strip()[:1] in ('Z', 'X') for ln in st.splitlines())\n"
            "                cmd = Path(f'/proc/{pid}/cmdline').read_bytes().decode('utf-8', errors='ignore')\n"
            "                if not dead and (not lid or lid in cmd):\n"
            "                    bg_tasks.append({'stage': meta.get('stage', slot_dir.name), 'pid': pid, 'script': meta.get('script_name', '')})\n"
            "        except Exception:\n"
            "            pass\n"
            "info = {\n"
            "    'drive_mounted': os.path.ismount(drive_mount),\n"
            "    'qwen_tts_installed': importlib.util.find_spec('qwen_tts') is not None,\n"
            "    'ffmpeg_installed': shutil.which('ffmpeg') is not None,\n"
            "    'sox_installed': shutil.which('sox') is not None,\n"
            "    'env_state_ready': env_state.exists(),\n"
            "    'gpu': gpu,\n"
            "    'active_bg_tasks': bg_tasks,\n"
            "}\n"
            f"print({PROBE_MARKER!r} + json.dumps(info, ensure_ascii=False), flush=True)\n"
        )
        res = self.exec_code(
            probe_code,
            stage="PROBE",
            timeout=30,
            local_timeout=max(60.0, self._startup_overhead_timeout(extra=15.0)),
            capture=True,
            check=False,
        )
        if res.returncode != 0:
            err = f"{res.stdout}\n{res.stderr}".strip()
            if self._is_auth_error(err):
                raise PipelineError(f"Colab CLI 认证异常:\n{err}")
            transient_reason = self._classify_transient_exec_error(err)
            if transient_reason is not None:
                raise PipelineError(
                    f"探测 Colab 会话 `{self.session}` 持续超时或通信异常（{transient_reason}）。\n"
                    "可能原因：\n"
                    "  1. 该会话的 Jupyter 内核正被先前的前台任务占用（在内核空闲前，新命令会被串行队列阻塞）；\n"
                    "  2. Colab 代理或本地网络暂时不可达。\n"
                    f"建议先确认云盘任务目录是否仍在推进；若需强制释放并重建会话，请执行: python3 {Path(__file__).name} -s {self.session} --stop"
                )
            return None
        parsed = extract_marker_json(f"{res.stdout}\n{res.stderr}", PROBE_MARKER)
        if parsed is None:
            return None
        self.session_active = True
        return parsed


def ensure_session_and_drive_ready(
    runner: ColabRunner,
    logger: RunLogger,
    *,
    drive_mount: str,
    env_state_file: str,
) -> dict[str, Any]:
    logger.info("ENV", f"🔎 检查 Colab 会话 `{runner.session}` 状态...")
    state = runner.probe_session(drive_mount, env_state_file)
    if state is None:
        logger.info("ENV", f"ℹ️ 未检测到活跃会话 `{runner.session}`，将自动新建并挂载 Google Drive。")
        runner.new_session()
        runner.mount_drive(drive_mount)
        state = {
            "drive_mounted": True,
            "qwen_tts_installed": False,
            "ffmpeg_installed": False,
            "sox_installed": False,
            "env_state_ready": False,
            "gpu": runner.gpu,
        }
    else:
        logger.info(
            "ENV",
            f"✅ 复用已有会话 `{runner.session}` (GPU={state.get('gpu') or 'unknown'}, "
            f"Drive={state['drive_mounted']}, QwenTTS={state['qwen_tts_installed']}, "
            f"ffmpeg={state['ffmpeg_installed']}, sox={state['sox_installed']})",
        )
        active_bg = state.get("active_bg_tasks") or []
        if active_bg:
            bg_desc = ", ".join(
                f"{t.get('stage')}({t.get('script')}, PID={t.get('pid')})"
                for t in active_bg
                if isinstance(t, dict)
            )
            if bg_desc:
                logger.info("ENV", f"🛰️ 检测到该会话已有运行中的云端后台任务: {bg_desc}")
        if not state.get("drive_mounted"):
            runner.mount_drive(drive_mount)
            state["drive_mounted"] = True
    return state


def ensure_tts_deps_ready(
    runner: ColabRunner,
    logger: RunLogger,
    state: dict[str, Any],
    *,
    args: argparse.Namespace,
) -> None:
    ready = (
        state.get("qwen_tts_installed")
        and state.get("ffmpeg_installed")
        and state.get("sox_installed")
        and state.get("env_state_ready")
    )
    if args.force_setup or not ready:
        logger.info("CELL1", "\n=== Step 1/4: 安装 Qwen3-TTS 与音频依赖 (Cell1.py) ===")
        runner.exec_file(
            CELL1_PATH,
            stage="CELL1",
            timeout=0,
            env_vars={
                "DRIVE_MOUNT_POINT": args.drive_mount,
                "TTS_ENV_STATE_FILE": args.env_state_file,
                "HF_CACHE_DIR": args.hf_cache_dir,
                "LOCAL_WORK_ROOT": args.local_work_root,
                "INSTALL_ASR_DEPS": "0" if args.asr_mode == "off" else "1",
                "ENABLE_FLASH_ATTN": "1" if args.enable_flash_attn else "0",
                "USE_TF": "0",
                "TRANSFORMERS_NO_TF": "1",
            },
            detached=True,
        )
    else:
        logger.info("CELL1", "⏭️ 跳过 Cell1.py（Qwen3-TTS、sox、ffmpeg 与环境档案已就绪）。")


def list_drive_books(
    runner: ColabRunner,
    logger: RunLogger,
    target_dir: str,
    max_depth: int = 2,
) -> list[dict[str, Any]]:
    if runner.dry_run:
        logger.info("LIST_DRIVE", f"[DRY-RUN] 列出云盘书籍目录: {target_dir}")
        return []
    code = (
        "import json, os, re\n"
        "from pathlib import Path\n"
        f"base = Path({target_dir!r})\n"
        f"max_depth = {max_depth!r}\n"
        f"book_exts = {BOOK_EXTS!r}\n"
        f"text_exts = {TEXT_EXTS!r}\n"
        "if not base.exists():\n"
        f"    print({LIST_BOOKS_MARKER!r} + json.dumps({{'exists': False, 'items': []}}, ensure_ascii=False), flush=True)\n"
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
        "            if f.startswith('.'):\n"
        "                continue\n"
        "            if Path(f).suffix.lower() in book_exts:\n"
        "                fp = cur / f\n"
        "                try:\n"
        "                    sz = fp.stat().st_size\n"
        "                except OSError:\n"
        "                    sz = 0\n"
        "                items.append({'path': str(fp), 'rel': str(fp.relative_to(base)), 'kind': 'file', 'size': sz})\n"
        f"    print({LIST_BOOKS_MARKER!r} + json.dumps({{'exists': True, 'items': items}}, ensure_ascii=False), flush=True)\n"
    )
    res = runner.exec_code(code, stage="LIST_DRIVE", timeout=60, capture=True, check=True)
    data = extract_marker_json(f"{res.stdout}\n{res.stderr}", LIST_BOOKS_MARKER)
    if not data or not data.get("exists"):
        raise PipelineError(f"云盘目录不存在: {target_dir}")
    return list(data.get("items", []))


def list_drive_voices(
    runner: ColabRunner,
    logger: RunLogger,
    voices_dir: str,
) -> list[dict[str, Any]]:
    if runner.dry_run:
        logger.info("LIST_VOICES", f"[DRY-RUN] 列出云盘音色库: {voices_dir}")
        return []
    code = (
        "import json\n"
        "from pathlib import Path\n"
        f"base = Path({voices_dir!r})\n"
        "audio_exts = {'.wav', '.mp3', '.m4a', '.flac', '.ogg', '.opus', '.aac'}\n"
        "if not base.is_dir():\n"
        f"    print({LIST_VOICES_MARKER!r} + json.dumps({{'exists': False, 'voices': []}}, ensure_ascii=False), flush=True)\n"
        "else:\n"
        "    voices = []\n"
        "    for child in sorted(base.iterdir(), key=lambda p: p.name.lower()):\n"
        "        if not child.is_dir() or child.name.startswith('.'):\n"
        "            continue\n"
        "        audios = sorted(p.name for p in child.iterdir() if p.is_file() and p.suffix.lower() in audio_exts)\n"
        "        voices.append({\n"
        "            'name': child.name,\n"
        "            'audio_files': audios,\n"
        "            'has_ref_txt': (child / 'ref.txt').is_file(),\n"
        "            'has_auto_txt': (child / 'ref.auto.txt').is_file(),\n"
        "        })\n"
        f"    print({LIST_VOICES_MARKER!r} + json.dumps({{'exists': True, 'voices': voices}}, ensure_ascii=False), flush=True)\n"
    )
    res = runner.exec_code(code, stage="LIST_VOICES", timeout=60, capture=True, check=True)
    data = extract_marker_json(f"{res.stdout}\n{res.stderr}", LIST_VOICES_MARKER)
    if not data:
        raise PipelineError("无法解析云盘音色库扫描结果。")
    if not data.get("exists"):
        logger.warn("LIST_VOICES", f"⚠️ 云盘音色库目录尚不存在: {voices_dir}")
        return []
    return list(data.get("voices", []))


def resolve_and_verify_remote_inputs(
    runner: ColabRunner,
    logger: RunLogger,
    raw_inputs: list[str],
    *,
    drive_mount: str,
    drive_root: str,
    as_chapter_dir: bool = False,
    batch_dir: bool = False,
    download_only: bool = False,
) -> list[tuple[str, bool]]:
    """校验并展开 Google Drive 输入，返回 [(remote_path, is_chapter_dir), ...]。"""
    normalized_paths = [resolve_drive_path(raw, drive_mount, drive_root) for raw in raw_inputs]
    if runner.dry_run:
        logger.info("VERIFY_INPUT", f"[DRY-RUN] 校验云盘输入路径: {', '.join(normalized_paths)}")
        return [(p, as_chapter_dir) for p in normalized_paths]

    code = (
        "import json, re\n"
        "from pathlib import Path\n"
        f"paths = {normalized_paths!r}\n"
        f"book_exts = {BOOK_EXTS!r}\n"
        "def nat_key(name):\n"
        "    return ([int(s) if s.isdigit() else s.lower() for s in re.split(r'(\\d+)', name)], name)\n"
        "results = []\n"
        "for p_str in paths:\n"
        "    p = Path(p_str)\n"
        "    if p.is_dir():\n"
        "        files = []\n"
        "        for child in p.iterdir():\n"
        "            if child.name.startswith('.'):\n"
        "                continue\n"
        "            if child.is_file() and child.suffix.lower() in book_exts:\n"
        "                try:\n"
        "                    sz = child.stat().st_size\n"
        "                except OSError:\n"
        "                    sz = 0\n"
        "                files.append({'path': str(child), 'name': child.name, 'ext': child.suffix.lower(), 'size': sz})\n"
        "        files.sort(key=lambda item: nat_key(item['name']))\n"
        "        results.append({'path': p_str, 'kind': 'dir', 'files': files})\n"
        "    elif p.is_file():\n"
        "        try:\n"
        "            sz = p.stat().st_size\n"
        "        except OSError:\n"
        "            sz = 0\n"
        "        results.append({'path': p_str, 'kind': 'file', 'ext': p.suffix.lower(), 'size': sz})\n"
        "    else:\n"
        "        sugg = []\n"
        "        if p.parent.is_dir():\n"
        "            sugg = sorted(\n"
        "                [f.name for f in p.parent.iterdir() if not f.name.startswith('.') and (f.is_dir() or f.suffix.lower() in book_exts)],\n"
        "                key=nat_key,\n"
        "            )[:20]\n"
        "        results.append({'path': p_str, 'kind': 'missing', 'suggestions': sugg})\n"
        f"print({CHECK_INPUT_MARKER!r} + json.dumps({{'results': results}}, ensure_ascii=False), flush=True)\n"
    )
    res = runner.exec_code(code, stage="VERIFY_INPUT", timeout=60, capture=True, check=True)
    data = extract_marker_json(f"{res.stdout}\n{res.stderr}", CHECK_INPUT_MARKER)
    if not data or "results" not in data:
        raise PipelineError("无法解析远程云盘路径校验结果。")

    expanded: list[tuple[str, bool]] = []
    seen: set[str] = set()
    errors: list[str] = []

    def _add(p: str, is_ch_dir: bool) -> None:
        norm = posixpath.normpath(p)
        if norm not in seen:
            seen.add(norm)
            expanded.append((norm, is_ch_dir))

    for item in data["results"]:
        kind = item["kind"]
        p_str = item["path"]
        if kind == "file":
            if item.get("ext") not in BOOK_EXTS:
                errors.append(f"不支持的文件格式: {p_str}（支持 {', '.join(BOOK_EXTS)}）")
                continue
            logger.info("VERIFY_INPUT", f"📄 已确认云盘书籍: {p_str} ({format_bytes(item.get('size', 0))})")
            _add(p_str, False)
        elif kind == "dir":
            files = sorted(item.get("files", []), key=lambda f: natural_sort_key(f["name"]))
            if not files:
                errors.append(f"云盘目录中未找到 .txt / .md / .epub 文件: {p_str}")
                continue
            has_epub = any(f["ext"] == ".epub" for f in files)
            txt_names = [f["name"] for f in files if f["ext"] in TEXT_EXTS]
            treat_as_chapter_dir = as_chapter_dir or (not batch_dir and looks_like_chapter_folder(txt_names, has_epub))

            if treat_as_chapter_dir:
                logger.info(
                    "VERIFY_INPUT",
                    f"📂 识别为单书分章目录: {p_str}（共 {len(txt_names)} 个章节文本；若需按多书批处理请加 --batch-dir）",
                )
                _add(p_str, True)
            else:
                logger.info(
                    "VERIFY_INPUT",
                    f"📚 识别为多书批处理目录: {p_str}（共 {len(files)} 本书；若这是单本书的分章文件夹请加 --as-chapter-dir）",
                )
                for idx, f_item in enumerate(files, start=1):
                    logger.info("VERIFY_INPUT", f"   [{idx}] {f_item['name']} ({format_bytes(f_item.get('size', 0))})")
                    _add(f_item["path"], False)
        else:
            if download_only:
                logger.info("VERIFY_INPUT", f"ℹ️ --download-only 模式：按任务名直接读取已有云盘成品: {p_str}")
                _add(p_str, as_chapter_dir)
                continue
            msg = f"云盘中找不到文件或目录: {p_str}"
            sugg = item.get("suggestions") or []
            if sugg:
                msg += "\n   该目录下可见项:\n   - " + "\n   - ".join(sugg)
            errors.append(msg)

    if errors:
        raise PipelineError("\n".join(errors))
    if not expanded:
        raise PipelineError("未解析到任何待处理书籍。")
    return expanded


def build_jobs(
    resolved_inputs: list[tuple[str, bool]],
    *,
    drive_work_root: str,
    local_out_root: Path,
    custom_name: str | None = None,
    preview: bool = False,
) -> list[TtsJob]:
    if custom_name and len(resolved_inputs) > 1:
        raise PipelineError("--name 仅支持在单本任务时指定。")

    jobs: list[TtsJob] = []
    used_names: set[str] = set()
    for remote_path, is_ch_dir in resolved_inputs:
        p = PurePosixPath(remote_path)
        raw_name = custom_name if custom_name else (p.name if is_ch_dir else p.stem)
        base_name = sanitize_job_name(raw_name)
        job_name = base_name
        suffix = 2
        while job_name in used_names:
            job_name = f"{base_name}_{suffix}"
            suffix += 1
        used_names.add(job_name)

        remote_job_dir = posixpath.join(drive_work_root, job_name)
        local_dir_name = f"{job_name}_preview" if preview else job_name
        jobs.append(
            TtsJob(
                raw_input=remote_path,
                remote_input_path=remote_path,
                is_chapter_dir=is_ch_dir,
                job_name=job_name,
                remote_job_dir=remote_job_dir,
                local_out_dir=local_out_root / local_dir_name,
            )
        )
    return jobs


def pack_and_download_all_chapters(
    runner: ColabRunner,
    logger: RunLogger,
    job: TtsJob,
) -> None:
    """将整书 .m4b + chapters/*.m4a + 报告打包为 Colab 本地单 ZIP 高速拉回并安全解压。"""
    remote_zip = f"/tmp/{sanitize_log_token(job.job_name)}_audiobook_all.zip"
    local_zip = job.local_out_dir.parent / f".{sanitize_log_token(job.job_name)}_download.zip"

    if not runner.dry_run:
        pack_code = (
            "import json, os, zipfile\n"
            "from pathlib import Path\n"
            f"job_dir = Path({job.remote_job_dir!r})\n"
            f"out_zip = Path({remote_zip!r})\n"
            "out_zip.unlink(missing_ok=True)\n"
            "targets = []\n"
            "for p in sorted(job_dir.iterdir()):\n"
            "    if p.is_file() and p.suffix.lower() in ('.m4b', '.json', '.md'):\n"
            "        targets.append((p, p.name))\n"
            "ch_dir = job_dir / 'chapters'\n"
            "if ch_dir.is_dir():\n"
            "    for p in sorted(ch_dir.iterdir()):\n"
            "        if p.is_file() and p.suffix.lower() == '.m4a':\n"
            "            targets.append((p, f'chapters/{p.name}'))\n"
            "with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_STORED) as zf:\n"
            "    for fp, arc in targets:\n"
            "        zf.write(fp, arcname=arc)\n"
            "info = {'zip_path': str(out_zip), 'file_count': len(targets), 'size_bytes': out_zip.stat().st_size}\n"
            f"print({BUNDLE_MARKER!r} + json.dumps(info, ensure_ascii=False), flush=True)\n"
        )
        res = runner.exec_code(pack_code, stage="PACK_ALL", timeout=0, capture=False, check=True)
        info = extract_marker_json(res.stdout, BUNDLE_MARKER)
        if info:
            logger.info("PACK_ALL", f"📦 已打包全套音频 ({info['file_count']} 个文件, {format_bytes(info['size_bytes'])})")

    try:
        runner.download(remote_zip, local_zip)
    finally:
        if not runner.dry_run:
            runner.exec_code(
                f"from pathlib import Path\nPath({remote_zip!r}).unlink(missing_ok=True)\n",
                stage="CLEANUP",
                timeout=30,
                capture=True,
                check=False,
            )

    if runner.dry_run:
        return

    job.local_out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(local_zip, "r") as zf:
        base_resolved = job.local_out_dir.resolve()
        for member in zf.infolist():
            if member.is_dir():
                continue
            target = (job.local_out_dir / member.filename).resolve()
            if base_resolved not in target.parents and target != base_resolved:
                raise PipelineError(f"ZIP 路径越界拒绝解压: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    local_zip.unlink(missing_ok=True)
    logger.info("DOWNLOAD", f"✅ 全套分章 .m4a 与整书 .m4b 已解压至: {job.local_out_dir}")


def run_single_job(
    runner: ColabRunner,
    logger: RunLogger,
    job: TtsJob,
    *,
    args: argparse.Namespace,
    hf_token: str = "",
) -> dict[str, Any]:
    job_t0 = time.monotonic()
    result: dict[str, Any] = {
        "job_name": job.job_name,
        "remote_input_path": job.remote_input_path,
        "remote_job_dir": job.remote_job_dir,
        "local_out_dir": str(job.local_out_dir),
        "preview": args.preview,
        "status": "running",
        "elapsed_s": 0.0,
        "remote_result": None,
        "error": None,
    }

    banner = (
        "\n" + "=" * 76 + "\n"
        f"🎧 任务: {job.job_name}{' [试听预览]' if args.preview else ''}\n"
        f"   源文本       : {job.remote_input_path} ({'分章目录' if job.is_chapter_dir else '单文件'})\n"
        f"   云盘任务目录 : {job.remote_job_dir}\n"
        f"   双音色配置   : 主讲={args.voice} | 标题与引用={args.secondary_voice or '(沿用主讲)'}\n"
        f"   Rolling ICL  : 窗口 K={args.rolling_window} | 声纹锁定={not args.no_pin_speaker} | 质检={args.asr_mode}\n"
        f"   本地报告目录 : {job.local_out_dir}\n"
        + "=" * 76
    )
    logger.info("JOB", banner)

    try:
        if not args.download_only:
            logger.info("CELL2", "\n=== Step 2/4: 纯正文提取、Rolling ICL 规划与双音色准备 (Cell2.py) ===")
            cell2_env = {
                "INPUT_PATH": job.remote_input_path,
                "JOB_DIR": job.remote_job_dir,
                "DRIVE_VOICES_DIR": args.drive_voices_dir,
                "VOICE_NAME": args.voice,
                "SECONDARY_VOICE_NAME": args.secondary_voice or "",
                "CHUNK_MIN_CHARS": str(args.chunk_min_chars),
                "CHUNK_TARGET_CHARS": str(args.chunk_target_chars),
                "CHUNK_MAX_CHARS": str(args.chunk_max_chars),
                "ROLLING_WINDOW": str(args.rolling_window),
                "FORCE_LANGUAGE": args.language,
                "PREVIEW_MODE": "1" if args.preview else "0",
                "PREVIEW_MAX_CHARS": str(args.preview_max_chars),
                "CHAPTER_SELECTION": args.chapters or "",
                "BOOK_TITLE": args.book_title or "",
                "BOOK_AUTHOR": args.book_author or "",
                "PRONUNCIATION_DICT": args.pronunciation_dict or "",
                "ASR_MODEL_SIZE": args.asr_model,
                "ASR_DEVICE": args.asr_device,
                "ASR_COMPUTE_TYPE": args.asr_compute_type,
                "HF_CACHE_DIR": args.hf_cache_dir,
                "HF_SKIP_COLAB_SECRETS": "1",
                "FORCE_REPLAN": "1" if args.force_replan else "0",
            }
            if hf_token:
                cell2_env["HF_TOKEN"] = hf_token
            runner.exec_file(CELL2_PATH, stage="CELL2", timeout=0, env_vars=cell2_env)

            logger.info("CELL3", "\n=== Step 3/4: Rolling ICL 语音合成、两级质检与分章母带 (Cell3.py) ===")
            cell3_env = {
                "JOB_DIR": job.remote_job_dir,
                "MODEL_ID": args.model_id,
                "TTS_ENV_STATE_FILE": args.env_state_file,
                "HF_CACHE_DIR": args.hf_cache_dir,
                "HF_SKIP_COLAB_SECRETS": "1",
                "USE_TF": "0",
                "TRANSFORMERS_NO_TF": "1",
                "LOCAL_WORK_ROOT": args.local_work_root,
                "BATCH_SIZE": str(args.batch_size),
                "PIN_SPEAKER_EMBEDDING": "0" if args.no_pin_speaker else "1",
                "TEMPERATURE": str(args.temperature),
                "TOP_K": str(args.top_k),
                "TOP_P": str(args.top_p),
                "REPETITION_PENALTY": str(args.repetition_penalty),
                "ASR_MODE": args.asr_mode,
                "ASR_MODEL_SIZE": args.asr_model,
                "ASR_DEVICE": args.asr_device,
                "ASR_COMPUTE_TYPE": args.asr_compute_type,
                "ASR_MAX_CER": str(args.asr_max_cer),
                "MAX_RETRIES": str(args.max_retries),
                "CHECKPOINT_EVERY_CHAINS": str(args.checkpoint_every),
                "CHAPTER_SELECTION": args.chapters or "",
                "RERUN_CHAPTERS": args.rerun_chapter or "",
                "AUDIO_BITRATE": args.bitrate,
                "TARGET_LUFS": str(args.lufs),
                "PREVIEW_MODE": "1" if args.preview else "0",
            }
            if hf_token:
                cell3_env["HF_TOKEN"] = hf_token
            runner.exec_file(CELL3_PATH, stage="CELL3", timeout=0, env_vars=cell3_env, detached=True)
        else:
            logger.info("CELL3", "⏭️ --download-only 模式：跳过 Cell2.py 与 Cell3.py。")

        if args.skip_package and not args.preview:
            logger.info("CELL4", "⏭️ --skip-package 模式：跳过 .m4b 封装。")
            result["status"] = "success_skip_package"
            result["elapsed_s"] = round(time.monotonic() - job_t0, 2)
            return result

        logger.info("CELL4", "\n=== Step 4/4: 无损封装 .m4b 与生成质检汇总 (Cell4.py) ===")
        cell4_env = {
            "JOB_DIR": job.remote_job_dir,
            "LOCAL_WORK_ROOT": args.local_work_root,
            "PREVIEW_MODE": "1" if args.preview else "0",
            "STRICT_ALL_CHAPS": "0",
        }
        c4_res = runner.exec_file(CELL4_PATH, stage="CELL4", timeout=0, env_vars=cell4_env)
        remote_info = extract_marker_json(c4_res.stdout, RESULT_MARKER)
        result["remote_result"] = remote_info

        # 下载策略：
        # - preview 模式：自动拉回试听 .m4a + preview_script.md + 报告
        # - 完整模式：默认只拉回轻量 qc_report.json + summary.md；传 --download 拉回 .m4b；传 --download-all 拉回全套
        if args.preview:
            if remote_info:
                for key in ("preview_m4a", "preview_script", "qc_report", "summary_md"):
                    rpath = remote_info.get(key)
                    if rpath:
                        runner.download(rpath, job.local_out_dir / PurePosixPath(rpath).name)
        else:
            if args.download_all:
                pack_and_download_all_chapters(runner, logger, job)
            else:
                if remote_info:
                    for key in ("qc_report", "summary_md"):
                        rpath = remote_info.get(key)
                        if rpath:
                            runner.download(rpath, job.local_out_dir / PurePosixPath(rpath).name)
                    if args.download and remote_info.get("m4b_path"):
                        m4b_rpath = remote_info["m4b_path"]
                        runner.download(m4b_rpath, job.local_out_dir / PurePosixPath(m4b_rpath).name)

        result["status"] = "dry_run" if args.dry_run else "success"
        result["elapsed_s"] = round(time.monotonic() - job_t0, 2)

        logger.info("JOB", f"\n🎉 任务 `{job.job_name}` 完成！(耗时 {result['elapsed_s']:.1f}s)")
        if remote_info:
            if args.preview:
                logger.info("JOB", f"   🎧 本地试听目录: {job.local_out_dir}")
                logger.info("JOB", f"   📝 可同时对照查看 `preview_script.md` 与试听 `.m4a`，确认满意后再去掉 --preview 跑整书！")
            else:
                logger.info("JOB", f"   ☁️ 云盘整书 .m4b : {remote_info.get('m4b_path')}")
                logger.info("JOB", f"   ☁️ 云盘分章目录 : {remote_info.get('chapters_dir')}")
                logger.info("JOB", f"   📊 本地质检报告 : {job.local_out_dir}")
                if not args.download and not args.download_all:
                    logger.info("JOB", "   💡 成品已安全保存在 Google Drive；如需拉回本地，随时执行同命令加 `--download-only --download`。")
        return result
    except BaseException as exc:
        result["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        result["elapsed_s"] = round(time.monotonic() - job_t0, 2)
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise


def prompt_interactive_inputs(
    runner: ColabRunner,
    logger: RunLogger,
    *,
    args: argparse.Namespace,
) -> list[str]:
    cached_items: list[dict[str, Any]] = []
    logger.info("INTERACTIVE", f"📂 当前默认 Google Drive 根目录: {args.drive_root}")
    print("💡 可输入书籍文件（.txt/.md/.epub）、分章目录或书籍目录，多个用逗号分隔。", flush=True)
    print("💡 输入 `ls [目录]` 浏览云盘书籍；输入 `voices` 查看云盘音色库；输入 `q` 退出。\n", flush=True)

    while True:
        try:
            raw = input("请输入待转有声书的文本/目录（或 ls / voices / q）: ").strip()
        except (EOFError, KeyboardInterrupt):
            return []
        if not raw:
            continue
        if raw.lower() in ("q", "quit", "exit"):
            return []

        if raw.lower() == "voices":
            ensure_session_and_drive_ready(
                runner, logger, drive_mount=args.drive_mount, env_state_file=args.env_state_file
            )
            voices = list_drive_voices(runner, logger, args.drive_voices_dir)
            if not voices:
                print(f"⚠️ 音色库 {args.drive_voices_dir} 为空，请新建子目录并放入 ref.wav。", flush=True)
            else:
                print(f"\n🔊 云盘音色库 ({args.drive_voices_dir}):", flush=True)
                for v in voices:
                    txt_state = "ref.txt" if v["has_ref_txt"] else ("auto缓存" if v["has_auto_txt"] else "待ASR转写")
                    print(f"  - {v['name']} | 音频={v['audio_files']} | 逐字稿={txt_state}", flush=True)
            print("", flush=True)
            continue

        if raw.lower() == "ls" or raw.lower().startswith("ls "):
            sub = raw[2:].strip()
            target_dir = resolve_drive_path(sub, args.drive_mount, args.drive_root) if sub else args.drive_root
            ensure_session_and_drive_ready(
                runner, logger, drive_mount=args.drive_mount, env_state_file=args.env_state_file
            )
            cached_items = list_drive_books(runner, logger, target_dir)
            if not cached_items:
                print(f"⚠️ 目录 {target_dir} 下未找到 .txt / .md / .epub 文件。\n", flush=True)
                continue
            print(f"\n📋 {target_dir} 下的文本/电子书 ({len(cached_items)} 个):", flush=True)
            for idx, item in enumerate(cached_items, start=1):
                print(f"  [{idx}] {item['rel']} ({format_bytes(item['size'])})", flush=True)
            print("💡 可直接输入序号（如 `1` 或 `1,3`）、输入 `all` 全选，或直接输入路径：\n", flush=True)
            continue

        if raw.lower() in ("all", "*") and cached_items:
            return [item["path"] for item in cached_items]

        tokens = [t.strip() for t in re.split(r"[,，\n]+", raw) if t.strip()]
        selected: list[str] = []
        ok = True
        for tok in tokens:
            if tok.isdigit() and cached_items:
                idx = int(tok)
                if 1 <= idx <= len(cached_items):
                    selected.append(cached_items[idx - 1]["path"])
                else:
                    print(f"⚠️ 序号越界: {idx} (1-{len(cached_items)})", flush=True)
                    ok = False
                    break
            else:
                selected.append(tok)
        if ok and selected:
            return selected


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_tts.py",
        description="基于 Google Colab 与 Qwen/Qwen3-TTS-12Hz-1.7B-Base 的长篇中文非虚构有声书生产 CLI。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="Google Drive 内的文本文件（.txt/.md/.epub）、分章目录或书籍目录；留空进入交互模式。",
    )

    session_group = parser.add_argument_group("Colab 会话与硬件")
    session_group.add_argument("-s", "--session", default=os.environ.get("COLAB_SESSION", DEFAULT_SESSION), help=f"Colab 会话名（默认: {DEFAULT_SESSION}）")
    session_group.add_argument("--gpu", default=os.environ.get("COLAB_GPU", DEFAULT_GPU), help=f"GPU 档位 T4/L4/A100/H100/G4（默认: {DEFAULT_GPU}）")
    session_group.add_argument("--gpu-retries", type=int, default=int(os.environ.get("COLAB_GPU_RETRIES", str(DEFAULT_GPU_RETRIES))), help="单 GPU 抢卡重试次数")
    session_group.add_argument("--gpu-retry-delay", type=float, default=float(os.environ.get("COLAB_GPU_RETRY_DELAY", str(DEFAULT_GPU_RETRY_DELAY))), help="抢卡重试间隔秒数")
    session_group.add_argument("--gpu-fallback", default=os.environ.get("COLAB_GPU_FALLBACK", ""), help="自动备选 GPU 顺序，逗号分隔（如 A100,T4）")
    session_group.add_argument("--exec-retries", type=int, default=int(os.environ.get("COLAB_EXEC_RETRIES", str(DEFAULT_EXEC_RETRIES))), help="Colab 通信瞬断/超时重连次数")
    session_group.add_argument("--exec-retry-delay", type=float, default=float(os.environ.get("COLAB_EXEC_RETRY_DELAY", str(DEFAULT_EXEC_RETRY_DELAY))), help="Colab 通信断连/超时重试等待秒数")
    session_group.add_argument(
        "--request-timeout",
        type=int,
        default=int(
            os.environ.get("COLAB_REQUEST_TIMEOUT")
            or os.environ.get("REQUEST_TIMEOUT")
            or DEFAULT_COLAB_REQUEST_TIMEOUT
        ),
        help=f"colab CLI 底层单次建连/HTTP 请求超时秒数（透传 REQUEST_TIMEOUT，默认: {DEFAULT_COLAB_REQUEST_TIMEOUT}）",
    )
    session_group.add_argument(
        "--poll-interval",
        type=float,
        default=float(os.environ.get("COLAB_POLL_INTERVAL", str(DEFAULT_POLL_INTERVAL))),
        help=(
            "云端后台长任务（Cell1/Cell3）增量日志基础轮询间隔秒数"
            f"（空闲时自适应退避至最高 {DEFAULT_POLL_MAX_INTERVAL:g}s，默认: {DEFAULT_POLL_INTERVAL:g}）"
        ),
    )
    session_group.add_argument(
        "--poll-max-failures",
        type=int,
        default=int(os.environ.get("COLAB_POLL_MAX_FAILURES", str(DEFAULT_POLL_MAX_FAILURES))),
        help=f"云端后台任务轮询连续通信异常的最大自动重连次数（默认: {DEFAULT_POLL_MAX_FAILURES}）",
    )
    session_group.add_argument(
        "--foreground-exec",
        action="store_true",
        help="强制以旧版前台直连模式执行 Cell1/Cell3（默认启用云端独立后台 + 增量轮询防断连模式）",
    )
    session_group.add_argument("--high-mem", action="store_true", help="申请高内存运行时")
    session_group.add_argument("--stop", action="store_true", help="任务结束后自动释放 GPU（无输入时直接关闭会话）")
    session_group.add_argument("--force-setup", action="store_true", help="强制重跑 Cell1.py")
    session_group.add_argument("--enable-flash-attn", action="store_true", help="在 Cell1 尝试安装 flash-attn（默认使用免编译 PyTorch SDPA）")
    session_group.add_argument("--colab-bin", default=os.environ.get("COLAB_BIN", "colab"), help="colab CLI 路径")

    voice_group = parser.add_argument_group("双音色与模型参数")
    voice_group.add_argument("--voice", default=os.environ.get("TTS_VOICE", "default"), help="主讲音色名（对应音色库子目录，默认: default）")
    voice_group.add_argument("--secondary-voice", default=os.environ.get("TTS_SECONDARY_VOICE", ""), help="辅助音色名（用于标题和引用块；留空则沿用主讲）")
    voice_group.add_argument("--model-id", default=os.environ.get("TTS_MODEL_ID", DEFAULT_MODEL_ID), help=f"HF 模型 ID（默认: {DEFAULT_MODEL_ID}）")
    voice_group.add_argument("--language", default="auto", help="语言策略：auto（含英文术语用 Auto，纯中文用 Chinese）或显式指定 Chinese/English")

    rolling_group = parser.add_argument_group("Rolling ICL、切块与两级质检")
    rolling_group.add_argument("--rolling-window", type=int, default=4, help="每条 Rolling ICL 滚动链最大连续块数 K（默认: 4）")
    rolling_group.add_argument("--batch-size", type=int, default=0, help="跨链 GPU Batch 并发数（0=按 GPU 自动匹配）")
    rolling_group.add_argument("--no-pin-speaker", action="store_true", help="关闭滚动时的主锚点声纹向量锁定（默认开启防音色漂移）")
    rolling_group.add_argument("--chunk-min-chars", type=int, default=32, help="单块最小合并字数（默认: 32）")
    rolling_group.add_argument("--chunk-target-chars", type=int, default=68, help="单块目标字数（默认: 68，约 13-16 秒最佳滚动参考窗）")
    rolling_group.add_argument("--chunk-max-chars", type=int, default=95, help="单块最大字数（默认: 95）")
    rolling_group.add_argument("--temperature", type=float, default=0.65, help="基础采样温度（默认: 0.65）")
    rolling_group.add_argument("--top-k", type=int, default=50, help="Top-K 采样（默认: 50）")
    rolling_group.add_argument("--top-p", type=float, default=0.95, help="Top-P 采样（默认: 0.95）")
    rolling_group.add_argument("--repetition-penalty", type=float, default=1.05, help="重复惩罚系数（默认: 1.05）")
    rolling_group.add_argument("--asr-mode", choices=("suspicious", "all", "off"), default="suspicious", help="二级 ASR 质检模式（默认: suspicious，仅复检声学可疑块）")
    rolling_group.add_argument("--asr-model", default="small", help="faster-whisper 模型规格（默认: small）")
    rolling_group.add_argument("--asr-device", default="cpu", help="ASR 运行设备（默认: cpu，零显存占用且规避 cuDNN 冲突）")
    rolling_group.add_argument("--asr-compute-type", default="int8", help="ASR 量化精度（默认: int8）")
    rolling_group.add_argument("--asr-max-cer", type=float, default=0.28, help="ASR 校验允许的最大字错率 CER（默认: 0.28）")
    rolling_group.add_argument("--max-retries", type=int, default=3, help="单块质检不达标时的最大重试次数（默认: 3）")
    rolling_group.add_argument("--checkpoint-every", type=int, default=4, help="每完成多少条滚动链向 Drive 同步一次检查点（默认: 4）")

    scope_group = parser.add_argument_group("试听、章节范围与母带交付")
    scope_group.add_argument("--preview", action="store_true", help="试听模式：仅合成前约 2 分钟（含标题+正文+引用），自动拉回本地试听与清洗对照稿")
    scope_group.add_argument("--preview-max-chars", type=int, default=520, help="试听模式目标字数（默认: 520）")
    scope_group.add_argument("--chapters", default="", help="仅合成指定 1-indexed 章节（如 '1-3,5'）")
    scope_group.add_argument("--rerun-chapter", default="", help="强制重跑指定章节号（如 '12' 或 '3,12'），完成后重新封装 .m4b")
    scope_group.add_argument("--as-chapter-dir", action="store_true", help="强制把传入目录视为单本书的分章文件夹")
    scope_group.add_argument("--batch-dir", action="store_true", help="强制把传入目录按多本独立书籍批量展开")
    scope_group.add_argument("--force-replan", action="store_true", help="强制重新运行文本清洗与切块规划（忽略已有 book_plan.json）")
    scope_group.add_argument("--book-title", default="", help="手动指定元数据书名（仅单书有效）")
    scope_group.add_argument("--book-author", default="", help="手动指定元数据作者")
    scope_group.add_argument("--pronunciation-dict", default="", help="云盘自定义多音字/术语替换词典 JSON 路径")
    scope_group.add_argument("--bitrate", default="80k", help="AAC 码率（默认: 80k，推荐 64k-96k）")
    scope_group.add_argument("--lufs", type=float, default=-16.0, help="响度均衡目标 LUFS（默认: -16）")
    scope_group.add_argument("--skip-package", action="store_true", help="仅合成到分章 .m4a，跳过 .m4b 封装")
    scope_group.add_argument("--download", action="store_true", help="完成后将云盘整书 .m4b 下载到本地（默认仅拉回质检报告）")
    scope_group.add_argument("--download-all", action="store_true", help="完成后将整书 .m4b 与全部分章 .m4a 一并打包拉回本地")
    scope_group.add_argument("--download-only", action="store_true", help="跳过合成，直接运行封装/汇总并按 --download 参数拉回本地")

    path_group = parser.add_argument_group("路径与日志")
    path_group.add_argument("-o", "--local-out", type=Path, default=DEFAULT_LOCAL_OUT, help=f"本地输出与报告目录（默认: {DEFAULT_LOCAL_OUT}）")
    path_group.add_argument("--drive-mount", default=os.environ.get("DRIVE_MOUNT_POINT", DEFAULT_DRIVE_MOUNT))
    path_group.add_argument("--drive-root", default=os.environ.get("DRIVE_ROOT", DEFAULT_DRIVE_ROOT))
    path_group.add_argument("--drive-work-root", default=os.environ.get("DRIVE_TTS_WORK_ROOT", DEFAULT_DRIVE_WORK_ROOT))
    path_group.add_argument("--drive-voices-dir", default=os.environ.get("DRIVE_VOICES_DIR", DEFAULT_DRIVE_VOICES_DIR))
    path_group.add_argument("--env-state-file", default=os.environ.get("TTS_ENV_STATE_FILE", DEFAULT_ENV_STATE_FILE))
    path_group.add_argument("--hf-cache-dir", default=os.environ.get("HF_CACHE_DIR", DEFAULT_HF_CACHE_DIR))
    path_group.add_argument(
        "--env-file",
        type=Path,
        default=Path(os.environ["TTS_ENV_FILE"]) if os.environ.get("TTS_ENV_FILE", "").strip() else None,
        help=f"可选本地 .env 文件路径（用于读取 HF_TOKEN；默认自动查找当前目录或 {DEFAULT_ENV_FILE.name}）",
    )
    path_group.add_argument("--local-work-root", default=os.environ.get("LOCAL_WORK_ROOT", DEFAULT_LOCAL_WORK_ROOT))
    path_group.add_argument("--name", default=None, help="自定义单书任务名")
    path_group.add_argument("--log-dir", type=Path, default=Path(os.environ.get("TTS_LOG_DIR", str(DEFAULT_LOG_DIR))))
    path_group.add_argument("--no-log", action="store_true", help="禁用本地日志文件")
    path_group.add_argument("--verbose-remote", action="store_true", help="不过滤云端框架冗长 INFO/Warning")

    misc_group = parser.add_argument_group("浏览与演练")
    misc_group.add_argument("--list-drive", nargs="?", const="", default=None, metavar="SUBDIR", help="列出云盘指定目录下的 .txt/.md/.epub 书籍")
    misc_group.add_argument("--list-voices", action="store_true", help="列出云盘音色库中的可用音色")
    misc_group.add_argument("--dry-run", action="store_true", help="仅打印计划与 colab 命令，不实际执行")

    args = parser.parse_args(argv)
    if args.as_chapter_dir and args.batch_dir:
        parser.error("--as-chapter-dir 与 --batch-dir 不能同时指定")
    if args.rolling_window <= 0:
        parser.error("--rolling-window 必须为正整数")
    if args.batch_size < 0:
        parser.error("--batch-size 不能为负数")
    if args.max_retries <= 0:
        parser.error("--max-retries 必须为正整数")
    if args.request_timeout <= 0:
        parser.error("--request-timeout 必须为正整数")
    if args.poll_interval <= 0:
        parser.error("--poll-interval 必须大于 0")
    if args.poll_max_failures <= 0:
        parser.error("--poll-max-failures 必须为正整数")
    if args.chunk_max_chars < args.chunk_target_chars or args.chunk_target_chars < args.chunk_min_chars:
        parser.error("必须满足 --chunk-min-chars <= --chunk-target-chars <= --chunk-max-chars")
    return args


def main(argv: list[str] | None = None) -> int:
    run_t0 = time.monotonic()
    raw_argv = list(sys.argv if argv is None else ["run_tts.py", *argv])
    args = parse_args(argv)

    stop_only = args.stop and not args.inputs and args.list_drive is None and not args.list_voices
    initial_tag = build_log_tag(
        args.inputs,
        custom_name=args.name,
        stop_only=stop_only,
        list_drive=args.list_drive is not None,
        list_voices=args.list_voices,
        preview=args.preview,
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
    logger.json_block(
        "INFO",
        "INIT",
        "启动环境与参数",
        {
            "started_at": logger.started_dt.isoformat(timespec="seconds"),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "argv": raw_argv,
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        },
    )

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
        request_timeout=args.request_timeout,
        poll_interval=args.poll_interval,
        poll_max_failures=args.poll_max_failures,
        foreground_exec=args.foreground_exec,
        filter_remote_noise=not args.verbose_remote,
        dry_run=args.dry_run,
    )

    job_summaries: list[dict[str, Any]] = []
    exit_code = 0
    final_status = "success"
    final_error: str | None = None

    try:
        hf_token, hf_token_source = resolve_hf_token(args.env_file)
        if hf_token:
            logger.register_secret(hf_token)
            logger.info(
                "AUTH",
                f"🔑 已加载 HF_TOKEN ({mask_secret_value(hf_token)}，来源: {hf_token_source})，"
                "将安全透传至 Colab 并跳过 Colab Secrets 查询。",
            )
        else:
            logger.debug("AUTH", "未检测到本地 HF_TOKEN，将在非 UI 模式下跳过 Colab Secrets 查询（匿名访问公开模型）。")

        runner.verify_cli_available()

        if stop_only:
            runner.stop_session()
            return 0

        if args.list_voices:
            ensure_session_and_drive_ready(
                runner, logger, drive_mount=args.drive_mount, env_state_file=args.env_state_file
            )
            voices = list_drive_voices(runner, logger, args.drive_voices_dir)
            if not voices:
                logger.warn("LIST_VOICES", f"⚠️ 目录 {args.drive_voices_dir} 下未找到任何音色子目录。")
            else:
                logger.info("LIST_VOICES", f"\n🔊 云盘音色库 ({args.drive_voices_dir}, 共 {len(voices)} 个):")
                for idx, v in enumerate(voices, start=1):
                    txt_state = "ref.txt" if v["has_ref_txt"] else ("auto缓存" if v["has_auto_txt"] else "待ASR转写")
                    logger.info("LIST_VOICES", f"  [{idx}] {v['name']} | 音频={v['audio_files']} | 逐字稿={txt_state}")
            if args.stop:
                runner.stop_session()
            return 0

        if args.list_drive is not None:
            target_dir = (
                resolve_drive_path(args.list_drive, args.drive_mount, args.drive_root)
                if args.list_drive
                else args.drive_root
            )
            ensure_session_and_drive_ready(
                runner, logger, drive_mount=args.drive_mount, env_state_file=args.env_state_file
            )
            items = list_drive_books(runner, logger, target_dir)
            if not items:
                logger.warn("LIST_DRIVE", f"⚠️ 目录 {target_dir} 下未找到 .txt / .md / .epub 文件。")
            else:
                logger.info("LIST_DRIVE", f"\n📋 {target_dir} 下的书籍文件 ({len(items)} 个):")
                for idx, it in enumerate(items, start=1):
                    logger.info("LIST_DRIVE", f"  [{idx}] {it['rel']} ({format_bytes(it['size'])})")
            if args.stop:
                runner.stop_session()
            return 0

        raw_inputs = list(args.inputs)
        if not raw_inputs:
            raw_inputs = prompt_interactive_inputs(runner, logger, args=args)
            if not raw_inputs:
                final_status = "cancelled"
                return 0
            logger.rename_tag(build_log_tag(raw_inputs, custom_name=args.name, preview=args.preview))

        try:
            env_state = ensure_session_and_drive_ready(
                runner, logger, drive_mount=args.drive_mount, env_state_file=args.env_state_file
            )
            resolved_inputs = resolve_and_verify_remote_inputs(
                runner,
                logger,
                raw_inputs,
                drive_mount=args.drive_mount,
                drive_root=args.drive_root,
                as_chapter_dir=args.as_chapter_dir,
                batch_dir=args.batch_dir,
                download_only=args.download_only,
            )
            jobs = build_jobs(
                resolved_inputs,
                drive_work_root=args.drive_work_root,
                local_out_root=args.local_out,
                custom_name=args.name,
                preview=args.preview,
            )
            logger.json_block(
                "INFO",
                "JOB",
                f"已生成 {len(jobs)} 个有声书任务",
                [{k: str(v) if isinstance(v, Path) else v for k, v in asdict(j).items()} for j in jobs],
            )

            if not args.download_only:
                ensure_tts_deps_ready(runner, logger, env_state, args=args)

            for idx, job in enumerate(jobs, start=1):
                if len(jobs) > 1:
                    logger.info("JOB", f"\n📚 正在处理第 {idx}/{len(jobs)} 本书...")
                job_summaries.append(run_single_job(runner, logger, job, args=args, hf_token=hf_token))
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
            "\n⚠️ 检测到用户中断（已完成的章节 .m4a 与最新增量检查点已安全保存在 Google Drive，下次运行自动断点续传）。",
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
