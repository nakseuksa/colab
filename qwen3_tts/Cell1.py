"""Qwen3-TTS 有声书 Pipeline Step 1: 校验 Drive 挂载、探测 GPU 规格并安装依赖。

支持 Colab CLI 与 Colab 网页端直接运行:
    colab new -s qwen3tts --gpu L4
    colab drivemount -s qwen3tts
    colab exec -s qwen3tts --timeout 0 -f qwen3_tts/Cell1.py

环境变量配置:
    DRIVE_MOUNT_POINT       : Google Drive 挂载点（默认 /content/drive）
    TTS_ENV_STATE_FILE      : 写入环境契约 JSON 的路径（默认 /content/qwen3_tts_env.json）
    HF_CACHE_DIR            : HuggingFace 本地缓存目录（默认 /content/hf_cache）
    LOCAL_WORK_ROOT         : Colab 本地高速盘临时工作目录（默认 /content/qwen3_tts_work）
    QWEN_TTS_SPEC           : qwen-tts 安装版本规范（默认 qwen-tts）
    NUMPY_SPEC              : numpy 安装版本规范（默认 numpy<2.6，规避 2.6 与 Colab 预装 TF/Numba 兼容问题）
    INSTALL_ASR_DEPS        : 1=安装 faster-whisper 用于两级质检及缺省 ref.txt 转写（默认 1）
    ENABLE_FLASH_ATTN       : 1=在 Ampere+ GPU 上额外尝试安装 flash-attn（默认 0，使用 PyTorch 原生 SDPA 免编译）
    COLAB_AUTO_MOUNT_DRIVE  : 1=未挂载时允许调用 google.colab.drive.mount 交互挂载（网页端适用）
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# 本流水线仅使用 PyTorch 后端；禁用 transformers 隐式导入 Colab 预装的 TensorFlow，
# 避免 TF 与新版 NumPy 等基础库冲突并加快冷启动。
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

DRIVE_MOUNT_POINT = os.environ.get("DRIVE_MOUNT_POINT", "/content/drive")
TTS_ENV_STATE_FILE = Path(os.environ.get("TTS_ENV_STATE_FILE", "/content/qwen3_tts_env.json"))
HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR", "/content/hf_cache")
LOCAL_WORK_ROOT = os.environ.get("LOCAL_WORK_ROOT", "/content/qwen3_tts_work")
QWEN_TTS_SPEC = os.environ.get("QWEN_TTS_SPEC", "qwen-tts")
NUMPY_SPEC = os.environ.get("NUMPY_SPEC", "numpy<2.6")
INSTALL_ASR_DEPS = os.environ.get("INSTALL_ASR_DEPS", "1").strip().lower() not in ("0", "false", "no")
ENABLE_FLASH_ATTN = os.environ.get("ENABLE_FLASH_ATTN", "0").strip().lower() in ("1", "true", "yes")
ALLOW_INTERACTIVE_MOUNT = os.environ.get("COLAB_AUTO_MOUNT_DRIVE", "0").strip().lower() in ("1", "true", "yes")


def ensure_drive_mounted(mount_point: str = DRIVE_MOUNT_POINT) -> bool:
    """校验 Google Drive 挂载状态，CLI 模式下避免触发阻塞式 OAuth 侧信道。"""
    if os.path.ismount(mount_point):
        print(f"✅ 检测到 Google Drive 已挂载: {mount_point}", flush=True)
        return True

    if ALLOW_INTERACTIVE_MOUNT:
        try:
            from google.colab import drive

            drive.mount(mount_point)
            print(f"✅ Google Drive 交互式挂载成功: {mount_point}", flush=True)
            return True
        except Exception as exc:
            raise RuntimeError(f"❌ Google Drive 挂载失败: {exc}") from exc

    raise RuntimeError(
        f"❌ 未检测到已挂载的 Google Drive ({mount_point})。\n"
        "👉 在 Colab CLI 中请先执行: colab drivemount -s <session_name>\n"
        "   （如在网页端交互运行，可设置环境变量 COLAB_AUTO_MOUNT_DRIVE=1 后重试）"
    )


def run_cmd(cmd: list[str], desc: str, *, check: bool = True) -> int:
    """通过 subprocess 实时流式输出命令进度，便于 Colab CLI 捕获日志。"""
    t0 = time.monotonic()
    print(f"📦 {desc}: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    proc.wait()
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        print(f"⚠️ {desc} 退出码 {proc.returncode} (耗时 {elapsed:.1f}s)", flush=True)
        if check:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    else:
        print(f"⏱️ {desc} 完成 (耗时 {elapsed:.1f}s)", flush=True)
    return proc.returncode


def ensure_system_audio_tools() -> None:
    """确保系统已安装 ffmpeg、ffprobe 与 sox（qwen-tts 在 Colab 上强依赖 sox/libsndfile）。"""
    missing_bins = [b for b in ("ffmpeg", "ffprobe", "sox") if shutil.which(b) is None]
    if not missing_bins:
        print("✅ 系统音频工具已就绪: ffmpeg / ffprobe / sox", flush=True)
        return

    if shutil.which("apt-get") is None:
        raise RuntimeError(f"❌ 缺少系统音频工具 {missing_bins} 且未找到 apt-get。")

    print(f"🔧 检测到缺少系统音频工具 {missing_bins}，正在通过 apt-get 安装...", flush=True)
    run_cmd(["apt-get", "update", "-qq"], "更新 apt 软件源")
    run_cmd(
        ["apt-get", "install", "-y", "-qq", "ffmpeg", "sox", "libsox-fmt-all", "libsndfile1"],
        "安装 ffmpeg / sox / libsndfile1",
    )


def recommend_hardware_profile(
    *,
    cuda_available: bool,
    gpu_name: str,
    vram_gb: float,
    compute_capability: tuple[int, int] | None,
    flash_attn_installed: bool,
) -> dict[str, Any]:
    """根据 GPU 架构与显存推荐精度、Attention 实现与 Rolling ICL 跨链 Batch 并发数。"""
    if not cuda_available or compute_capability is None:
        return {
            "device": "cpu",
            "dtype": "float32",
            "attn_implementation": "sdpa",
            "recommended_batch_size": 1,
            "asr_device": "cpu",
            "asr_compute_type": "int8",
        }

    major, minor = compute_capability
    sm = major * 10 + minor
    # Ampere (sm_80+) 原生支持高效 BF16；T4 (sm_75) 需回退 FP16
    dtype = "bfloat16" if sm >= 80 else "float16"
    attn = "flash_attention_2" if (sm >= 80 and flash_attn_installed) else "sdpa"

    upper_name = gpu_name.upper()
    if vram_gb >= 70 or "H100" in upper_name or ("A100" in upper_name and vram_gb >= 70):
        batch_size = 10
    elif vram_gb >= 36 or "A100" in upper_name:
        batch_size = 8
    elif vram_gb >= 20 or "L4" in upper_name or "A10G" in upper_name:
        batch_size = 6
    elif vram_gb >= 14 or "T4" in upper_name:
        batch_size = 2
    else:
        batch_size = 1

    return {
        "device": "cuda:0",
        "dtype": dtype,
        "attn_implementation": attn,
        "recommended_batch_size": batch_size,
        # 轻量 ASR 默认跑在 CPU int8：零显存竞争，且规避 Colab 上 ctranslate2/cuDNN 版本冲突
        "asr_device": "cpu",
        "asr_compute_type": "int8",
    }


def detect_gpu_and_build_env_state() -> dict[str, Any]:
    """探测当前运行时的 PyTorch/CUDA/GPU 规格并生成契约配置。"""
    cuda_available = False
    gpu_name = "CPU"
    vram_gb = 0.0
    cc: tuple[int, int] | None = None
    torch_version = "unknown"

    try:
        import torch

        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_gb = round(props.total_memory / (1024**3), 2)
            cc = (int(props.major), int(props.minor))
    except Exception as exc:
        print(f"⚠️ 探测 PyTorch/CUDA 信息异常: {exc}", flush=True)

    flash_attn_installed = False
    try:
        import flash_attn  # noqa: F401

        flash_attn_installed = True
    except Exception:
        flash_attn_installed = False

    profile = recommend_hardware_profile(
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        compute_capability=cc,
        flash_attn_installed=flash_attn_installed,
    )

    state: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "compute_capability": list(cc) if cc is not None else None,
        "flash_attn_installed": flash_attn_installed,
        "hf_cache_dir": HF_CACHE_DIR,
        "local_work_root": LOCAL_WORK_ROOT,
        "asr_deps_installed": INSTALL_ASR_DEPS,
        **profile,
    }
    return state


def install_python_dependencies() -> None:
    """使用 uv 安装 Qwen3-TTS、文本解析、音频处理与轻量 ASR 依赖。"""
    if shutil.which("uv") is None:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "-U", "uv"], "安装 uv")

    packages = [
        QWEN_TTS_SPEC,
        "hf_transfer",
        "huggingface_hub",
        "soundfile",
        NUMPY_SPEC,
        "scipy",
        "ebooklib",
        "beautifulsoup4",
        "lxml",
    ]
    if INSTALL_ASR_DEPS:
        packages.append("faster-whisper")

    run_cmd(["uv", "pip", "install", "--system", "-U", *packages], "安装 Qwen3-TTS 与有声书核心依赖")

    if ENABLE_FLASH_ATTN:
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
                rc = run_cmd(
                    ["uv", "pip", "install", "--system", "--no-build-isolation", "flash-attn"],
                    "尝试安装 flash-attn（失败将自动回退 PyTorch SDPA）",
                    check=False,
                )
                if rc != 0:
                    print("ℹ️ flash-attn 安装未成功，将继续使用 PyTorch 原生 SDPA。", flush=True)
        except Exception as exc:
            print(f"ℹ️ 跳过 flash-attn 安装（将使用 SDPA）: {exc}", flush=True)


def verify_imports() -> None:
    """安装后快速校验核心模块是否可正常导入。"""
    import importlib.metadata as importlib_metadata

    import qwen_tts  # noqa: F401
    import soundfile  # noqa: F401
    import bs4  # noqa: F401

    if INSTALL_ASR_DEPS:
        import faster_whisper  # noqa: F401

    versions: list[str] = []
    for pkg in ("qwen-tts", "transformers", "torch", "numpy", "numba"):
        try:
            versions.append(f"{pkg}=={importlib_metadata.version(pkg)}")
        except Exception:
            pass
    ver_str = f" | {' '.join(versions)}" if versions else ""
    print(f"✅ 核心 Python 模块导入校验通过 (qwen_tts / soundfile / bs4){ver_str}", flush=True)


def main() -> None:
    t0 = time.monotonic()
    print(
        f"🔎 [Cell1] Python={sys.version.split()[0]} ({sys.executable}) | "
        f"DRIVE_MOUNT_POINT={DRIVE_MOUNT_POINT} | QWEN_TTS_SPEC={QWEN_TTS_SPEC} | "
        f"NUMPY_SPEC={NUMPY_SPEC} | USE_TF={os.environ.get('USE_TF', '')}",
        flush=True,
    )
    ensure_drive_mounted()
    ensure_system_audio_tools()
    install_python_dependencies()
    verify_imports()

    Path(HF_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    Path(LOCAL_WORK_ROOT).mkdir(parents=True, exist_ok=True)

    state = detect_gpu_and_build_env_state()
    TTS_ENV_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_state = TTS_ENV_STATE_FILE.with_suffix(".json.tmp")
    tmp_state.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_state.replace(TTS_ENV_STATE_FILE)

    print(
        f"🖥️ [Cell1] 硬件档案: GPU={state['gpu_name']} ({state['vram_gb']} GB, cc={state['compute_capability']}) | "
        f"dtype={state['dtype']} | attn={state['attn_implementation']} | "
        f"推荐跨链 Batch={state['recommended_batch_size']}",
        flush=True,
    )
    print(f"💾 [Cell1] 环境契约已写入: {TTS_ENV_STATE_FILE}", flush=True)
    print(f"✅ Qwen3-TTS 云端环境准备完成！(总耗时 {time.monotonic() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
