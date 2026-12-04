#!/usr/bin/env python3
"""MinerU 4.0 本地 Colab CLI 调度脚本。

功能:
1. 自动复用已有 Colab 会话；若会话不存在则新建 GPU 运行时（默认 L4）、挂载 Google Drive，
   并按需自动执行 Cell1.py（安装 MinerU 4.0）与 Cell2.py（原子拷贝模型到本地高速盘）。
2. 支持命令行传入一个或多个 Google Drive 内的 PDF 文件名/路径，也支持无参数交互式输入与云盘列表浏览。
3. 自动为每个 PDF 在 Google Drive 分配独立的中间批次 ZIP 目录（支持断线重连与断点续传）与合并目录，
   依次执行 Cell3.py（分批 OCR）与 Cell4.py（按页码数值顺序合并为 full_book.md + images/）。
4. 在 Colab 本地高速盘将合并结果打包为单个 ZIP，经 colab download 高速拉取到本地后自动校验并安全解压。
5. 默认保持会话以便连续处理后续文件；传入 --stop 可在完成后自动释放 GPU 资源。

示例:
    # 交互式输入 PDF 文件名
    python3 run_ocr.py

    # 直接指定 Google Drive 根目录下的 PDF 文件名
    python3 run_ocr.py 预代数_5_8.pdf

    # 指定子目录路径或完整云盘路径，完成后自动关闭会话
    python3 run_ocr.py books/math.pdf /content/drive/MyDrive/physics.pdf --stop

    # 浏览 Google Drive 中的 PDF 文件
    python3 run_ocr.py --list-drive

    # 仅关闭当前会话释放 GPU
    python3 run_ocr.py --stop
"""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
CELL1_PATH = SCRIPT_DIR / "Cell1.py"
CELL2_PATH = SCRIPT_DIR / "Cell2.py"
CELL3_PATH = SCRIPT_DIR / "Cell3.py"
CELL4_PATH = SCRIPT_DIR / "Cell4.py"

DEFAULT_SESSION = "mineru"
DEFAULT_GPU = "L4"
DEFAULT_DRIVE_MOUNT = "/content/drive"
DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive"
DEFAULT_DRIVE_WORK_ROOT = "/content/drive/MyDrive/mineru_ocr_jobs"
DEFAULT_DRIVE_MODELS_DIR = "/content/drive/MyDrive/mineru_home/models"
DEFAULT_LOCAL_MODELS_DIR = "/content/mineru_models"
DEFAULT_ENV_STATE_FILE = "/content/mineru_env.json"
DEFAULT_LOCAL_OUT = Path("./ocr_outputs")

PROBE_MARKER = "__MINERU_PROBE__:"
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


def resolve_drive_pdf_path(raw_input: str, drive_mount: str, drive_root: str) -> str:
    """将用户输入的相对文件名或云盘路径规范化为 Colab 内的绝对路径。"""
    text = raw_input.strip().strip('"').strip("'")
    if not text:
        raise PipelineError("输入的 PDF 路径为空。")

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


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> tuple[int, Path | None]:
    """防 Zip Slip 路径穿越地解压合并包，返回 (解压文件数, full_book.md 路径)。"""
    if not zip_path.exists() or zip_path.stat().st_size == 0:
        raise PipelineError(f"下载的压缩包不存在或为空: {zip_path}")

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

    return extracted_count, md_path


class ColabRunner:
    """封装 google-colab-cli (colab) 的调用、流式日志与远程探测。"""

    def __init__(
        self,
        colab_bin: str,
        session: str,
        gpu: str,
        high_mem: bool = False,
        dry_run: bool = False,
    ) -> None:
        self.colab_bin = colab_bin
        self.session = session
        self.gpu = gpu
        self.high_mem = high_mem
        self.dry_run = dry_run
        self.session_active = False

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
                "请先安装 google-colab-cli（例如: `uv tool install google-colab-cli` 或 `pip install google-colab-cli`），\n"
                "或通过 `--colab-bin /path/to/colab` / 环境变量 `COLAB_BIN` 指定路径。"
            )

    def _run_stream(
        self,
        args: list[str],
        *,
        stdin_text: str | None = None,
        capture: bool = False,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [self.colab_bin, *args]
        if self.dry_run:
            print(f"[DRY-RUN] {format_cmd(cmd)}", flush=True)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        if capture:
            proc = subprocess.run(
                cmd,
                input=stdin_text,
                capture_output=True,
                text=True,
                check=False,
            )
            if check and proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip()
                raise PipelineError(f"命令执行失败 (exit={proc.returncode}): {format_cmd(cmd)}\n{detail}")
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
            proc_stream.stdin.write(stdin_text)
            proc_stream.stdin.close()

        lines: list[str] = []
        for line in proc_stream.stdout:
            lines.append(line)
            if not line.startswith((PROBE_MARKER, CHECK_PDF_MARKER, LIST_PDF_MARKER, BUNDLE_MARKER)):
                print(line, end="", flush=True)
        returncode = proc_stream.wait()
        combined = "".join(lines)
        if check and returncode != 0:
            raise PipelineError(f"命令执行失败 (exit={returncode}): {format_cmd(cmd)}")
        return subprocess.CompletedProcess(cmd, returncode, combined, "")

    def exec_code(
        self,
        code: str,
        *,
        timeout: int = 60,
        env_vars: dict[str, str] | None = None,
        capture: bool = True,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        args = ["exec", "-s", self.session, "--timeout", str(timeout)]
        for k, v in (env_vars or {}).items():
            args.extend(["--env", f"{k}={v}"])
        return self._run_stream(args, stdin_text=code, capture=capture, check=check)

    def exec_file(
        self,
        script_path: Path,
        *,
        timeout: int = 0,
        env_vars: dict[str, str] | None = None,
    ) -> None:
        if not script_path.exists():
            raise PipelineError(f"找不到 Pipeline 脚本: {script_path}")
        args = ["exec", "-s", self.session, "--timeout", str(timeout)]
        for k, v in (env_vars or {}).items():
            args.extend(["--env", f"{k}={v}"])
        args.extend(["-f", str(script_path)])
        self._run_stream(args, capture=False, check=True)

    def new_session(self) -> None:
        args = ["new", "-s", self.session]
        if self.gpu and self.gpu.lower() != "none":
            args.extend(["--gpu", self.gpu])
        if self.high_mem:
            args.append("--high-mem")
        print(f"🚀 正在创建 Colab 会话 `{self.session}` (GPU={self.gpu})...", flush=True)
        self._run_stream(args, capture=False, check=True)
        self.session_active = True

    def mount_drive(self, drive_mount: str) -> None:
        args = ["drivemount", "-s", self.session]
        if posixpath.normpath(drive_mount) != DEFAULT_DRIVE_MOUNT:
            args.append(drive_mount)
        print(f"💾 正在挂载 Google Drive -> {drive_mount} ...", flush=True)
        self._run_stream(args, capture=False, check=True)

    def download(self, remote_path: str, local_path: Path) -> None:
        if not self.dry_run:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            if local_path.exists():
                local_path.unlink()
        args = ["download", "-s", self.session, remote_path, str(local_path)]
        print(f"⬇️ 正在下载 {remote_path} -> {local_path} ...", flush=True)
        self._run_stream(args, capture=False, check=True)

    def stop_session(self) -> None:
        args = ["stop", "-s", self.session]
        print(f"🛑 正在停止 Colab 会话 `{self.session}` 释放资源...", flush=True)
        self._run_stream(args, capture=False, check=False)
        self.session_active = False

    def probe_session(
        self,
        drive_mount: str,
        local_models_dir: str,
        env_state_file: str,
    ) -> dict[str, Any] | None:
        """探测会话是否存活以及 Drive/MinerU/模型状态。返回 None 表示会话不存在或未连接。"""
        if self.dry_run:
            print(f"[DRY-RUN] 探测会话 `{self.session}` 状态", flush=True)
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
        res = self.exec_code(probe_code, timeout=30, capture=True, check=False)
        if res.returncode != 0:
            err_text = (res.stderr or res.stdout or "").strip()
            lower_err = err_text.lower()
            if any(k in lower_err for k in ("not authenticated", "login", "oauth", "credential", "unauthorized")):
                raise PipelineError(f"Colab CLI 认证异常，请先登录认证:\n{err_text}")
            return None

        combined = f"{res.stdout}\n{res.stderr}"
        parsed = extract_marker_json(combined, PROBE_MARKER)
        if parsed is None:
            return None
        self.session_active = True
        return parsed


def ensure_environment_ready(
    runner: ColabRunner,
    *,
    drive_mount: str,
    drive_models_dir: str,
    local_models_dir: str,
    env_state_file: str,
    disable_cudnn: bool,
    force_setup: bool,
    need_mineru: bool = True,
) -> None:
    """确保 Colab 会话存活、Drive 已挂载，并按需运行 Cell1 & Cell2。"""
    print(f"🔎 检查 Colab 会话 `{runner.session}` 状态...", flush=True)
    state = runner.probe_session(drive_mount, local_models_dir, env_state_file)

    if state is None:
        print(f"ℹ️ 未检测到活跃会话 `{runner.session}`，将自动新建并初始化。", flush=True)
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
        print(
            f"✅ 复用已有会话 `{runner.session}` (GPU={gpu_desc}, "
            f"Drive={state['drive_mounted']}, MinerU={state['mineru_installed']}, "
            f"Models={state['models_ready']})",
            flush=True,
        )
        if not state.get("drive_mounted"):
            runner.mount_drive(drive_mount)

    if not need_mineru:
        return

    if force_setup or not state.get("mineru_installed"):
        print("\n=== Step 1/4: 安装依赖 (Cell1.py) ===", flush=True)
        runner.exec_file(
            CELL1_PATH,
            timeout=0,
            env_vars={"DRIVE_MOUNT_POINT": drive_mount},
        )
    else:
        print("⏭️ 跳过 Cell1.py（MinerU 已安装）。", flush=True)

    if force_setup or not (state.get("models_ready") and state.get("env_state_ready")):
        print("\n=== Step 2/4: 同步模型到本地高速盘并配置环境 (Cell2.py) ===", flush=True)
        runner.exec_file(
            CELL2_PATH,
            timeout=0,
            env_vars={
                "DRIVE_MODELS_DIR": drive_models_dir,
                "LOCAL_MODELS_DIR": local_models_dir,
                "MINERU_ENV_STATE_FILE": env_state_file,
                "MINERU_DISABLE_CUDNN": "1" if disable_cudnn else "0",
            },
        )
    else:
        print("⏭️ 跳过 Cell2.py（本地高速盘模型与环境契约已就绪）。", flush=True)


def list_drive_pdfs(runner: ColabRunner, target_dir: str, max_depth: int = 2) -> list[dict[str, Any]]:
    """列出 Google Drive 指定目录下的 PDF 文件。"""
    if runner.dry_run:
        print(f"[DRY-RUN] 列出云盘 PDF 目录: {target_dir}", flush=True)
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
    res = runner.exec_code(code, timeout=60, capture=True, check=True)
    data = extract_marker_json(f"{res.stdout}\n{res.stderr}", LIST_PDF_MARKER)
    if not data or not data.get("exists"):
        raise PipelineError(f"云盘目录不存在: {target_dir}")
    return list(data.get("files", []))


def verify_remote_pdfs(runner: ColabRunner, jobs: list[OcrJob]) -> None:
    """在开始耗时 OCR 前统一校验所有目标 PDF 是否存在于 Google Drive。"""
    if runner.dry_run:
        return

    paths = [j.remote_pdf_path for j in jobs]
    code = (
        "import json\n"
        "from pathlib import Path\n"
        f"paths = {paths!r}\n"
        "results = []\n"
        "for p_str in paths:\n"
        "    p = Path(p_str)\n"
        "    if p.is_file():\n"
        "        results.append({'path': p_str, 'exists': True, 'size': p.stat().st_size, 'suggestions': []})\n"
        "    else:\n"
        "        sugg = []\n"
        "        if p.parent.is_dir():\n"
        "            sugg = sorted([f.name for f in p.parent.iterdir() if f.is_file() and f.suffix.lower() == '.pdf'])[:20]\n"
        "        results.append({'path': p_str, 'exists': False, 'size': 0, 'suggestions': sugg})\n"
        f"print({CHECK_PDF_MARKER!r} + json.dumps({{'results': results}}, ensure_ascii=False), flush=True)\n"
    )
    res = runner.exec_code(code, timeout=60, capture=True, check=True)
    data = extract_marker_json(f"{res.stdout}\n{res.stderr}", CHECK_PDF_MARKER)
    if not data:
        raise PipelineError("无法解析远程 PDF 校验结果。")

    missing_msgs: list[str] = []
    for item in data["results"]:
        if item["exists"]:
            print(f"📄 已确认云盘文件: {item['path']} ({format_bytes(item['size'])})", flush=True)
        else:
            msg = f"❌ 云盘中找不到文件: {item['path']}"
            if item["suggestions"]:
                msg += "\n   该目录下现有的 PDF 文件:\n   - " + "\n   - ".join(item["suggestions"])
            missing_msgs.append(msg)

    if missing_msgs:
        raise PipelineError("\n".join(missing_msgs))


def pack_remote_merged_dir(runner: ColabRunner, job: OcrJob) -> dict[str, Any]:
    """在 Colab 本地高速盘将合并后的 full_book.md + images/ 打包为单个 ZIP，加速下载。"""
    if runner.dry_run:
        print(
            f"[DRY-RUN] 打包 {job.remote_merged_dir} -> {job.remote_bundle_zip}",
            flush=True,
        )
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
    res = runner.exec_code(pack_code, timeout=0, capture=False, check=True)
    info = extract_marker_json(res.stdout, BUNDLE_MARKER)
    if not info:
        raise PipelineError(f"远程打包完成但未能读取打包元信息: {job.remote_bundle_zip}")
    print(
        f"✅ 远程打包完成: {info['file_count']} 个文件（含 {info['image_count']} 张图片），"
        f"压缩包大小 {format_bytes(info['size_bytes'])}",
        flush=True,
    )
    return info


def cleanup_remote_bundle(runner: ColabRunner, remote_bundle_zip: str) -> None:
    if runner.dry_run:
        print(f"[DRY-RUN] 清理远程临时包: {remote_bundle_zip}", flush=True)
        return
    code = f"from pathlib import Path\nPath({remote_bundle_zip!r}).unlink(missing_ok=True)\n"
    runner.exec_code(code, timeout=30, capture=True, check=False)


def prompt_interactive_inputs(
    runner: ColabRunner,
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
    print(f"📂 当前默认 Google Drive 根目录: {drive_root}", flush=True)
    print("💡 提示: 可输入文件名（如 `预代数_5_8.pdf`）、相对路径（如 `books/a.pdf`）或完整 `/content/drive/...` 路径。", flush=True)
    print("💡 多个文件请用逗号分隔；输入 `ls` 浏览云盘 PDF；输入 `q` 退出。\n", flush=True)

    while True:
        try:
            raw = input("请输入待 OCR 的 PDF（或 ls / q）: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已取消。", flush=True)
            sys.exit(0)

        if not raw:
            continue
        if raw.lower() in ("q", "quit", "exit"):
            sys.exit(0)

        if raw.lower() == "ls" or raw.lower().startswith("ls "):
            sub = raw[2:].strip()
            target_dir = (
                resolve_drive_pdf_path(sub, drive_mount, drive_root)
                if sub
                else drive_root
            )
            ensure_environment_ready(
                runner,
                drive_mount=drive_mount,
                drive_models_dir=drive_models_dir,
                local_models_dir=local_models_dir,
                env_state_file=env_state_file,
                disable_cudnn=disable_cudnn,
                force_setup=force_setup,
                need_mineru=False,
            )
            cached_pdfs = list_drive_pdfs(runner, target_dir)
            if not cached_pdfs:
                print(f"⚠️ 目录 {target_dir} 下未找到 PDF 文件。", flush=True)
                continue
            print(f"\n📋 {target_dir} 下的 PDF 文件:", flush=True)
            for idx, item in enumerate(cached_pdfs, start=1):
                print(f"  [{idx}] {item['rel']} ({format_bytes(item['size'])})", flush=True)
            print("💡 可直接输入序号（如 `1` 或 `1,3`）或输入文件名：\n", flush=True)
            continue

        tokens = [t.strip() for t in re.split(r"[,，\n]+", raw) if t.strip()]
        resolved_inputs: list[str] = []
        valid = True
        for tok in tokens:
            if tok.isdigit() and cached_pdfs:
                idx = int(tok)
                if 1 <= idx <= len(cached_pdfs):
                    resolved_inputs.append(cached_pdfs[idx - 1]["path"])
                else:
                    print(f"⚠️ 序号超出范围: {idx}（有效范围 1-{len(cached_pdfs)}）", flush=True)
                    valid = False
                    break
            else:
                resolved_inputs.append(tok)
        if valid and resolved_inputs:
            return resolved_inputs


def run_single_job(
    runner: ColabRunner,
    job: OcrJob,
    *,
    args: argparse.Namespace,
) -> None:
    print("\n" + "=" * 72, flush=True)
    print(f"📘 任务: {job.job_name}", flush=True)
    print(f"   云盘 PDF     : {job.remote_pdf_path}", flush=True)
    print(f"   云盘批次目录 : {job.remote_zip_dir}", flush=True)
    print(f"   云盘合并目录 : {job.remote_merged_dir}", flush=True)
    print(f"   本地输出目录 : {job.local_extract_dir}", flush=True)
    print("=" * 72, flush=True)

    if not args.download_only:
        print("\n=== Step 3/4: 分批 OCR 解析 (Cell3.py) ===", flush=True)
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
        runner.exec_file(CELL3_PATH, timeout=0, env_vars=cell3_env)
    else:
        print("⏭️ --download-only 模式：跳过 Cell3.py。", flush=True)

    if args.skip_merge:
        print("⏭️ --skip-merge 模式：跳过合并与本地下载。", flush=True)
        return

    print("\n=== Step 4/4: 合并 ZIP 并下载到本地 (Cell4.py + colab download) ===", flush=True)
    cell4_env = {
        "ZIP_DIR": job.remote_zip_dir,
        "MERGED_DIR": job.remote_merged_dir,
    }
    runner.exec_file(CELL4_PATH, timeout=0, env_vars=cell4_env)

    pack_remote_merged_dir(runner, job)

    try:
        runner.download(job.remote_bundle_zip, job.local_bundle_zip)
    finally:
        cleanup_remote_bundle(runner, job.remote_bundle_zip)

    if args.dry_run:
        print(f"[DRY-RUN] 解压 {job.local_bundle_zip} -> {job.local_extract_dir}", flush=True)
        return

    print(f"📂 正在解压到本地目录: {job.local_extract_dir} ...", flush=True)
    extracted_count, md_path = safe_extract_zip(job.local_bundle_zip, job.local_extract_dir)
    if not args.keep_zip and job.local_bundle_zip.exists():
        job.local_bundle_zip.unlink()

    print(f"\n🎉 任务 `{job.job_name}` 全部完成！", flush=True)
    print(f"   📁 本地目录: {job.local_extract_dir}（共解压 {extracted_count} 个文件）", flush=True)
    if md_path is not None:
        print(f"   📄 Markdown: {md_path}", flush=True)
    images_dir = job.local_extract_dir / "images"
    if images_dir.is_dir():
        img_total = sum(1 for p in images_dir.rglob("*") if p.is_file())
        print(f"   🖼️ 图片目录: {images_dir}（{img_total} 张图片）", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_ocr.py",
        description="通过 Google Colab CLI 自动挂载模型、执行 MinerU 4.0 OCR Pipeline 并下载合并结果到本地。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "pdfs",
        nargs="*",
        help="Google Drive 内的 PDF 文件名、相对路径或完整 /content/drive/... 路径（留空则进入交互输入）。",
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
        help=f"新建会话时的 GPU 类型，如 T4/L4/A100/H100（默认: {DEFAULT_GPU}）",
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
    if args.batch_size <= 0:
        parser.error("--batch-size 必须为正整数")
    if args.total_pages < 0:
        parser.error("--total-pages 不能为负数")
    if args.total_pages > 0 and len(args.pdfs) > 1:
        parser.error("--total-pages 仅支持在单 PDF 任务时指定")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    runner = ColabRunner(
        colab_bin=args.colab_bin,
        session=args.session,
        gpu=args.gpu,
        high_mem=args.high_mem,
        dry_run=args.dry_run,
    )

    try:
        runner.verify_cli_available()

        # 单独传 --stop 且未传 PDF 和 --list-drive：直接关闭会话
        if args.stop and not args.pdfs and args.list_drive is None:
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
                drive_mount=args.drive_mount,
                drive_models_dir=args.drive_models_dir,
                local_models_dir=args.local_models_dir,
                env_state_file=args.env_state_file,
                disable_cudnn=not args.no_disable_cudnn,
                force_setup=args.force_setup,
                need_mineru=False,
            )
            pdfs = list_drive_pdfs(runner, target_dir)
            if not pdfs:
                print(f"⚠️ 目录 {target_dir} 下未找到 PDF 文件。", flush=True)
            else:
                print(f"\n📋 {target_dir} 下的 PDF 文件 ({len(pdfs)} 个):", flush=True)
                for idx, item in enumerate(pdfs, start=1):
                    print(f"  [{idx}] {item['rel']} ({format_bytes(item['size'])})", flush=True)
            if args.stop:
                runner.stop_session()
            return 0

        raw_inputs = list(args.pdfs)
        if not raw_inputs:
            raw_inputs = prompt_interactive_inputs(
                runner,
                drive_mount=args.drive_mount,
                drive_root=args.drive_root,
                drive_models_dir=args.drive_models_dir,
                local_models_dir=args.local_models_dir,
                env_state_file=args.env_state_file,
                disable_cudnn=not args.no_disable_cudnn,
                force_setup=args.force_setup,
            )

        jobs = build_jobs(
            raw_inputs=raw_inputs,
            drive_mount=args.drive_mount,
            drive_root=args.drive_root,
            drive_work_root=args.drive_work_root,
            local_out_root=args.local_out,
            custom_name=args.name,
        )

        need_mineru = not args.download_only
        try:
            ensure_environment_ready(
                runner,
                drive_mount=args.drive_mount,
                drive_models_dir=args.drive_models_dir,
                local_models_dir=args.local_models_dir,
                env_state_file=args.env_state_file,
                disable_cudnn=not args.no_disable_cudnn,
                force_setup=args.force_setup,
                need_mineru=need_mineru,
            )

            if not args.download_only:
                verify_remote_pdfs(runner, jobs)

            for idx, job in enumerate(jobs, start=1):
                if len(jobs) > 1:
                    print(f"\n📚 正在处理第 {idx}/{len(jobs)} 个文件...", flush=True)
                run_single_job(runner, job, args=args)
        finally:
            if args.stop and (runner.session_active or args.dry_run):
                runner.stop_session()

        if not args.stop:
            print(
                f"\n💡 会话 `{args.session}` 保持运行以便复用；如需释放 GPU 请执行:\n"
                f"   python3 {Path(__file__).name} -s {args.session} --stop",
                flush=True,
            )
        return 0

    except PipelineError as exc:
        print(f"\n❌ {exc}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print("\n⚠️ 检测到用户中断（已完成的批次 ZIP 已安全保存在 Google Drive，下次运行可自动断点续传）。", file=sys.stderr, flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
