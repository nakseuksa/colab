"""Qwen3-TTS 有声书 Pipeline Step 3: Rolling ICL 语音合成、两级质检、断点续传与分章母带压制。

核心特性:
1. 通过 HF_HUB_ENABLE_HF_TRANSFER=1 从 HuggingFace 直连加载 Qwen/Qwen3-TTS-12Hz-1.7B-Base 到 Colab 本地盘。
2. 锁定声纹的严格 Rolling ICL + 跨链 GPU Batch 并行：
   - 链内相邻切块用上一段音频与文本实时生成新 ref_code（延续语速语调与呼吸节奏）
   - 默认将 ref_spk_embedding 锁定为主锚点声纹，防止长链音色漂移
   - 换章、双音色切换或达到滚动窗口上限时重置回主锚点
   - 同一波次内对多条独立滚动链做 GPU 跨链 Batch 并行；若当前 qwen-tts 版本不支持异构 prompt 批量，自动透明降级为链内顺序
3. 两级质检与防误差传播（断链止损）：
   - 一级（全量声学规则）：检测字/秒语速边界、死静音占比、内部长停顿、削波爆音、低电平与尾音截断
   - 二级（可疑块 ASR 复检）：触发可疑阈值（或开启 asr_mode=all）时按需懒加载 CPU int8 faster-whisper 校验字错率 CER
   - 不达标自动换 seed/降温度重试（最多 MAX_RETRIES 次，末次切回主锚点兜底）；异常块绝不污染下一段滚动上下文
4. 防 Drive FUSE 拥塞的原子检查点：
   - 临时切块写在 Colab 本地高速盘，每完成 CHECKPOINT_EVERY_CHAINS 条滚动链打包单份 tar 原子同步到 Drive
   - 每章完成后做微淡入淡出 + 语义分级停顿拼接 + 两遍 EBU R128 响度均衡（默认 -16 LUFS）压成 AAC .m4a
   - .m4a 校验通过后自动清理该章零散检查点释放云盘空间

环境变量配置:
    JOB_DIR                  : Google Drive 任务目录（含 book_plan.json / preview_plan.json）
    MODEL_ID                 : HF 模型仓库（默认 Qwen/Qwen3-TTS-12Hz-1.7B-Base）
    TTS_ENV_STATE_FILE       : Cell1 环境契约 JSON 路径（默认 /content/qwen3_tts_env.json）
    HF_CACHE_DIR             : HF 本地缓存目录（默认 /content/hf_cache）
    HF_TOKEN                 : 可选 HuggingFace 访问令牌（CLI 模式由本地 .env 安全透传）
    HF_SKIP_COLAB_SECRETS    : 1=跳过 Colab Secrets 查询（非 UI 模式避免 10s 超时）；auto=默认按环境自动判断
    LOCAL_WORK_ROOT          : Colab 本地高速盘临时目录（默认 /content/qwen3_tts_work）
    BATCH_SIZE               : 跨链 Batch 并发数（0=按 GPU 自动决定）
    PIN_SPEAKER_EMBEDDING    : 1=滚动时锁定主锚点声纹向量防漂移（默认 1）
    TEMPERATURE              : 基础采样温度（默认 0.65）
    TOP_K                    : Top-K 采样（默认 50）
    TOP_P                    : Top-P 采样（默认 0.95）
    REPETITION_PENALTY       : 重复惩罚（默认 1.05）
    ASR_MODE                 : suspicious | all | off（默认 suspicious）
    ASR_MODEL_SIZE           : faster-whisper 模型（默认 small）
    ASR_DEVICE               : cpu | cuda（默认 cpu）
    ASR_COMPUTE_TYPE         : int8 | float16（默认 int8）
    ASR_MAX_CER              : ASR 最大允许字错率（默认 0.28）
    MAX_RETRIES              : 单块质检不达标最大重试次数（默认 3）
    CHECKPOINT_EVERY_CHAINS  : 每完成多少条滚动链向 Drive 同步一次检查点包（默认 4）
    CHAPTER_SELECTION        : 可选章节范围（如 "1-3,5"，留空合成全部）
    RERUN_CHAPTERS           : 可选强制重跑的章节号（如 "12" 或 "3,12"）
    AUDIO_BITRATE            : 输出 AAC 码率（默认 80k）
    TARGET_LUFS              : 响度均衡目标 LUFS（默认 -16）
    PREVIEW_MODE             : 1=试听预览模式（默认 0）
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# 必须在导入 huggingface_hub / qwen_tts 之前配置高速下载与本地缓存
HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR", "/content/hf_cache")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_HOME", HF_CACHE_DIR)
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import numpy as np

JOB_DIR = Path(os.environ.get("JOB_DIR", "/content/drive/MyDrive/qwen3_tts_jobs/default_book"))
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3-TTS-12Hz-1.7B-Base").strip()
TTS_ENV_STATE_FILE = Path(os.environ.get("TTS_ENV_STATE_FILE", "/content/qwen3_tts_env.json"))
LOCAL_WORK_ROOT = Path(os.environ.get("LOCAL_WORK_ROOT", "/content/qwen3_tts_work"))

BATCH_SIZE_ENV = int(os.environ.get("BATCH_SIZE", "0"))
PIN_SPEAKER_EMBEDDING = os.environ.get("PIN_SPEAKER_EMBEDDING", "1").strip().lower() not in ("0", "false", "no")
BASE_TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.65"))
TOP_K = int(os.environ.get("TOP_K", "50"))
TOP_P = float(os.environ.get("TOP_P", "0.95"))
REPETITION_PENALTY = float(os.environ.get("REPETITION_PENALTY", "1.05"))

ASR_MODE = os.environ.get("ASR_MODE", "suspicious").strip().lower()
ASR_MODEL_SIZE = os.environ.get("ASR_MODEL_SIZE", "small").strip()
ASR_DEVICE = os.environ.get("ASR_DEVICE", "cpu").strip()
ASR_COMPUTE_TYPE = os.environ.get("ASR_COMPUTE_TYPE", "int8").strip()
ASR_MAX_CER = float(os.environ.get("ASR_MAX_CER", "0.28"))
MAX_RETRIES = max(1, int(os.environ.get("MAX_RETRIES", "3")))
CHECKPOINT_EVERY_CHAINS = max(1, int(os.environ.get("CHECKPOINT_EVERY_CHAINS", "4")))

CHAPTER_SELECTION = os.environ.get("CHAPTER_SELECTION", "").strip()
RERUN_CHAPTERS = os.environ.get("RERUN_CHAPTERS", "").strip()
AUDIO_BITRATE = os.environ.get("AUDIO_BITRATE", "80k").strip()
TARGET_LUFS = float(os.environ.get("TARGET_LUFS", "-16"))
PREVIEW_MODE = os.environ.get("PREVIEW_MODE", "0").strip().lower() in ("1", "true", "yes")

DEFAULT_SAMPLE_RATE = 24000
MAX_ROLLING_REF_SEC = 16.5
MIN_ROLLING_REF_SEC = 2.2


def sanitize_filename(name: str, max_len: int = 48) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name.strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(" ._")
    return cleaned or "chapter"


def chapter_m4a_filename(chapter_idx: int, title: str) -> str:
    return f"{chapter_idx:04d}_{sanitize_filename(title)}.m4a"


def parse_chapter_selection(spec: str, valid_indices: set[int]) -> set[int]:
    if not spec.strip():
        return set(valid_indices)
    max_idx = max(valid_indices) if valid_indices else 0
    selected: set[int] = set()
    for part in re.split(r"[,，\s]+", spec.strip()):
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo = int(lo_s.strip()) if lo_s.strip() else 1
            hi = int(hi_s.strip()) if hi_s.strip() else max_idx
            if lo > hi:
                lo, hi = hi, lo
            for idx in range(lo, hi + 1):
                if idx in valid_indices:
                    selected.add(idx)
        else:
            idx = int(part)
            if idx in valid_indices:
                selected.add(idx)
    return selected


def estimate_effective_chars(text: str) -> float:
    """估算面向中文朗读语速统计的等效字数（1 个汉字≈1，1 个英文词≈2.4，1 个数字≈0.9）。"""
    cjk = len(re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf]", text))
    eng_words = len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text))
    digits = len(re.findall(r"\d", text))
    return max(1.0, cjk + eng_words * 2.4 + digits * 0.9)


def calc_max_new_tokens(texts: list[str]) -> int:
    """按 12Hz 帧率计算安全上限，防止自回归陷入死循环又不截断正常慢速播讲。"""
    max_eff = max((estimate_effective_chars(t) for t in texts), default=40.0)
    # 12 帧/秒，按保守最慢 1.8 字/秒估算并留余量
    est_seconds = max(8.0, (max_eff / 1.8) + 8.0)
    return max(240, min(1800, int(est_seconds * 12)))


def normalize_for_cer(text: str) -> str:
    """对中文非虚构与中英混排文本做宽容规范化，用于计算 ASR 字错率 CER。"""
    s = text.lower().strip()
    # 常见口语数字/百分号规范，避免 “20%” vs “百分之二十” 误报高 CER
    s = re.sub(r"百分之\s*([零一二三四五六七八九十百千万两\d.]+)", r"\1%", s)
    cn_digit = str.maketrans("〇零一二三四五六七八九两", "001234567892")
    # 仅替换连续汉字数字串（如年份“一九四九” -> “1949”），保留普通词句
    s = re.sub(r"[〇零一二三四五六七八九]{2,}", lambda m: m.group(0).translate(cn_digit), s)
    # 去掉标点与空白
    s = re.sub(r"[^\u4e00-\u9fff\u3400-\u4dbfa-z0-9]", "", s)
    return s


def compute_cer(reference: str, hypothesis: str) -> float:
    """计算规范化后的字符错误率 (Levenshtein / len(ref))。"""
    ref = normalize_for_cer(reference)
    hyp = normalize_for_cer(hypothesis)
    if not ref:
        return 0.0
    if not hyp:
        return 1.0
    # 空间 O(min(m, n)) Levenshtein
    if len(ref) < len(hyp):
        a, b = hyp, ref
    else:
        a, b = ref, hyp
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1] / max(1, len(ref))


def trim_edge_silence(
    wav: np.ndarray,
    sr: int,
    *,
    threshold_db: float = -44.0,
    pad_ms: float = 25.0,
) -> np.ndarray:
    """温柔裁剪音频首尾纯静音，同时保留 25ms 自然气口缓冲，绝不误切辅音或尾音。"""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return arr

    frame = max(1, int(sr * 0.01))  # 10ms 帧
    n_frames = arr.size // frame
    if n_frames <= 4:
        return arr

    trimmed_view = arr[: n_frames * frame].reshape(n_frames, frame)
    rms = np.sqrt(np.mean(trimmed_view * trimmed_view, axis=1) + 1e-12)
    threshold = 10.0 ** (threshold_db / 20.0)
    active = np.where(rms >= threshold)[0]
    if active.size == 0:
        return arr

    pad_samples = int(sr * (pad_ms / 1000.0))
    start = max(0, int(active[0]) * frame - pad_samples)
    end = min(arr.size, int(active[-1] + 1) * frame + pad_samples)
    return arr[start:end].copy()


def apply_micro_fades(wav: np.ndarray, sr: int, fade_ms: float = 8.0) -> np.ndarray:
    """对每段音频首尾施加 8ms 半余弦淡入淡出，彻底消除拼接时的点击声/直流阶跃。"""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1).copy()
    fade_samples = min(int(sr * (fade_ms / 1000.0)), arr.size // 4)
    if fade_samples <= 1:
        return arr
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_samples, dtype=np.float32)))
    arr[:fade_samples] *= ramp
    arr[-fade_samples:] *= ramp[::-1]
    return arr


@dataclass
class AcousticQCResult:
    status: str  # "pass" | "suspicious" | "fail"
    reasons: list[str]
    duration_s: float
    cps: float
    rms_db: float
    silence_ratio: float
    max_internal_gap_s: float
    clipping_ratio: float
    score: float  # 越大越好，用于在多次重试中选择最优候选


def evaluate_chunk_acoustic(wav: np.ndarray, sr: int, text: str) -> AcousticQCResult:
    """一级全量声学规则质检（纯 NumPy，毫秒级，零显存）。"""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    eff_chars = estimate_effective_chars(text)

    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return AcousticQCResult("fail", ["empty_or_non_finite"], 0.0, 0.0, -99.0, 1.0, 0.0, 1.0, -100.0)

    duration_s = arr.size / float(sr)
    if duration_s < 0.35:
        return AcousticQCResult("fail", [f"too_short({duration_s:.2f}s)"], duration_s, 99.0, -99.0, 1.0, 0.0, 0.0, -90.0)

    cps = eff_chars / max(duration_s, 0.05)
    rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
    rms_db = 20.0 * math.log10(max(rms, 1e-6))
    clipping_ratio = float(np.mean(np.abs(arr) >= 0.992))

    # 20ms 帧能量分析：静音占比与内部最长死静音
    frame = max(1, int(sr * 0.02))
    n_frames = max(1, arr.size // frame)
    frames = arr[: n_frames * frame].reshape(n_frames, frame)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    sil_thresh = 10.0 ** (-45.0 / 20.0)
    is_sil = frame_rms < sil_thresh
    silence_ratio = float(np.mean(is_sil))

    max_gap_frames = 0
    cur_gap = 0
    for flag in is_sil:
        if flag:
            cur_gap += 1
            if cur_gap > max_gap_frames:
                max_gap_frames = cur_gap
        else:
            cur_gap = 0
    max_internal_gap_s = max_gap_frames * (frame / float(sr))

    # 尾音截断检测：末 25ms RMS 高于整体 RMS 的 1.35 倍且无衰减迹象
    tail_len = min(arr.size, max(1, int(sr * 0.025)))
    tail_rms = float(np.sqrt(np.mean(arr[-tail_len:] ** 2) + 1e-12))
    abrupt_tail = tail_rms > rms * 1.35 and tail_rms > 0.08

    fail_reasons: list[str] = []
    suspicious_reasons: list[str] = []

    # 短标题（<= 10 字）语速允许更慢且停顿略多
    short_chunk = eff_chars <= 10.0
    min_hard_cps = 0.8 if short_chunk else 1.5
    min_warn_cps = 1.4 if short_chunk else 2.2
    max_warn_cps = 7.2 if short_chunk else 6.4
    max_hard_cps = 10.5 if short_chunk else 9.0

    if rms_db < -42.0:
        fail_reasons.append(f"near_silent({rms_db:.1f}dB)")
    if clipping_ratio > 0.02:
        fail_reasons.append(f"clipping({clipping_ratio:.3f})")
    if cps < min_hard_cps:
        fail_reasons.append(f"too_slow_or_loop(cps={cps:.2f})")
    elif cps < min_warn_cps:
        suspicious_reasons.append(f"slow_cps({cps:.2f})")
    if cps > max_hard_cps:
        fail_reasons.append(f"too_fast_or_skip(cps={cps:.2f})")
    elif cps > max_warn_cps:
        suspicious_reasons.append(f"fast_cps({cps:.2f})")
    if silence_ratio > 0.68:
        fail_reasons.append(f"excess_silence({silence_ratio:.2f})")
    elif silence_ratio > 0.45:
        suspicious_reasons.append(f"high_silence({silence_ratio:.2f})")
    if max_internal_gap_s > 2.6:
        fail_reasons.append(f"long_internal_gap({max_internal_gap_s:.2f}s)")
    elif max_internal_gap_s > 1.7:
        suspicious_reasons.append(f"internal_gap({max_internal_gap_s:.2f}s)")
    if abrupt_tail:
        suspicious_reasons.append("abrupt_tail")

    # 综合评分：越接近理想 4.1 cps、静音越少、无削波分越高
    score = (
        100.0
        - abs(cps - 4.1) * 12.0
        - silence_ratio * 40.0
        - clipping_ratio * 500.0
        - max(0.0, max_internal_gap_s - 0.8) * 15.0
        - (40.0 if fail_reasons else 0.0)
        - (10.0 if suspicious_reasons else 0.0)
    )

    if fail_reasons:
        return AcousticQCResult(
            "fail", fail_reasons + suspicious_reasons, duration_s, cps, rms_db, silence_ratio, max_internal_gap_s, clipping_ratio, score
        )
    if suspicious_reasons:
        return AcousticQCResult(
            "suspicious", suspicious_reasons, duration_s, cps, rms_db, silence_ratio, max_internal_gap_s, clipping_ratio, score
        )
    return AcousticQCResult(
        "pass", [], duration_s, cps, rms_db, silence_ratio, max_internal_gap_s, clipping_ratio, score
    )


class LazyASRVerifier:
    """二级可疑块 ASR 复检器：仅在首次触发可疑块（或 asr_mode=all）时懒加载，零闲置开销。"""

    def __init__(self, model_size: str, device: str, compute_type: str) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model: Any = None

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            print(
                f"🔍 [Cell3] 首次触发二级 ASR 复检，懒加载 faster-whisper "
                f"({self.model_size}, {self.device}/{self.compute_type})...",
                flush=True,
            )
            self._model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        return self._model

    def verify(self, wav: np.ndarray, sr: int, target_text: str, max_cer: float) -> tuple[bool, float, str]:
        """将音频重采样至 16kHz 喂给 faster-whisper，返回 (是否通过, cer, 转写文本)。"""
        model = self._ensure_loaded()
        arr = np.asarray(wav, dtype=np.float32).reshape(-1)
        if sr != 16000 and arr.size > 0:
            # 轻量线性重采样至 16kHz（对于语音 ASR 校验精度足够且无额外依赖）
            new_len = max(1, int(round(arr.size * 16000.0 / sr)))
            x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
            arr_16k = np.interp(x_new, x_old, arr).astype(np.float32)
        else:
            arr_16k = arr

        segments, _ = model.transcribe(arr_16k, beam_size=3, vad_filter=False)
        hyp = "".join(seg.text for seg in segments).strip()
        cer = compute_cer(target_text, hyp)
        return (cer <= max_cer), cer, hyp


def pin_speaker_embedding_from_master(rolling_item: Any, master_item: Any) -> Any:
    """将滚动生成的 VoiceClonePromptItem 的全局声纹向量锁定为主锚点声纹，防止长链漂移。"""
    master_emb = getattr(master_item, "ref_spk_embedding", None)
    rolling_emb = getattr(rolling_item, "ref_spk_embedding", None)
    if master_emb is None or rolling_emb is None:
        return rolling_item
    if hasattr(master_emb, "shape") and hasattr(rolling_emb, "shape") and master_emb.shape != rolling_emb.shape:
        return rolling_item

    pinned_emb = master_emb.clone() if hasattr(master_emb, "clone") else master_emb
    try:
        setattr(rolling_item, "ref_spk_embedding", pinned_emb)
        return rolling_item
    except Exception:
        if dataclasses.is_dataclass(rolling_item):
            return dataclasses.replace(rolling_item, ref_spk_embedding=pinned_emb)
        return rolling_item


def make_chunk_seed(chunk_id: str, attempt: int) -> int:
    digest = hashlib.sha256(f"{chunk_id}:attempt:{attempt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def set_generation_seed(seed: int) -> None:
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def load_env_profile() -> dict[str, Any]:
    if TTS_ENV_STATE_FILE.is_file():
        try:
            return json.loads(TTS_ENV_STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    # 独立网页运行时自动回退实时探测
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            sm = props.major * 10 + props.minor
            vram = props.total_memory / (1024**3)
            dtype = "bfloat16" if sm >= 80 else "float16"
            batch = 10 if vram >= 70 else (8 if vram >= 36 else (6 if vram >= 20 else 2))
            return {
                "device": "cuda:0",
                "dtype": dtype,
                "attn_implementation": "sdpa",
                "recommended_batch_size": batch,
                "gpu_name": props.name,
            }
    except Exception:
        pass
    return {
        "device": "cpu",
        "dtype": "float32",
        "attn_implementation": "sdpa",
        "recommended_batch_size": 1,
        "gpu_name": "CPU",
    }


def _is_colab_ui_interactive() -> bool:
    """判断当前是否运行在 Colab 交互式内核中（而非普通无头脚本进程）。"""
    try:
        from IPython import get_ipython  # type: ignore[import-not-found]

        ip = get_ipython()
        if ip is None:
            return False
        return "google.colab" in type(ip).__module__
    except Exception:
        return False


def should_skip_colab_secrets() -> bool:
    """在非 UI 模式或已提供环境变量 HF_TOKEN 时，跳过 Colab Secrets 保险箱查询。"""
    raw = os.environ.get("HF_SKIP_COLAB_SECRETS", "auto").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    if os.environ.get("HF_TOKEN", "").strip() or os.environ.get("HUGGING_FACE_HUB_TOKEN", "").strip():
        return True
    return not _is_colab_ui_interactive()


def configure_huggingface_auth(*, tag: str = "Cell3", verbose: bool = True) -> dict[str, Any]:
    """规范 HF_TOKEN 环境变量，并在非 UI 模式下屏蔽 huggingface_hub 的 Colab Secrets 超时查询。"""
    token = os.environ.get("HF_TOKEN", "").strip() or os.environ.get("HUGGING_FACE_HUB_TOKEN", "").strip()
    if token:
        os.environ["HF_TOKEN"] = token
    elif "HF_TOKEN" in os.environ and not os.environ["HF_TOKEN"].strip():
        os.environ.pop("HF_TOKEN", None)

    skip_colab = should_skip_colab_secrets()
    patched_modules: list[str] = []
    for mod_name in ("huggingface_hub.utils._auth", "huggingface_hub.utils._token", "huggingface_hub.utils"):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        if hasattr(mod, "_get_token_from_google_colab"):
            if skip_colab:
                if not hasattr(mod, "_orig_get_token_from_google_colab"):
                    setattr(mod, "_orig_get_token_from_google_colab", getattr(mod, "_get_token_from_google_colab"))
                setattr(mod, "_get_token_from_google_colab", lambda: None)
                for flag_name in ("_GOOGLE_COLAB_SECRET_CHECKED", "_IS_GOOGLE_COLAB_CHECKED"):
                    if hasattr(mod, flag_name):
                        setattr(mod, flag_name, True)
                if hasattr(mod, "_GOOGLE_COLAB_SECRET"):
                    setattr(mod, "_GOOGLE_COLAB_SECRET", None)
                patched_modules.append(mod_name)
            elif hasattr(mod, "_orig_get_token_from_google_colab"):
                setattr(mod, "_get_token_from_google_colab", getattr(mod, "_orig_get_token_from_google_colab"))
        elif mod_name.endswith(("._auth", "._token")) and hasattr(mod, "is_google_colab"):
            if skip_colab:
                if not hasattr(mod, "_orig_is_google_colab"):
                    setattr(mod, "_orig_is_google_colab", getattr(mod, "is_google_colab"))
                setattr(mod, "is_google_colab", lambda: False)
                patched_modules.append(mod_name)
            elif hasattr(mod, "_orig_is_google_colab"):
                setattr(mod, "is_google_colab", getattr(mod, "_orig_is_google_colab"))

    if verbose:
        if token and skip_colab:
            print(f"🔑 [{tag}] 已启用透传 HF_TOKEN (len={len(token)})，并跳过 Colab Secrets 查询。", flush=True)
        elif token:
            print(f"🔑 [{tag}] 已启用环境变量 HF_TOKEN (len={len(token)})。", flush=True)
        elif skip_colab:
            print(f"ℹ️ [{tag}] 非 UI 模式：已跳过 Colab Secrets 查询（匿名访问公开模型）。", flush=True)

    return {
        "has_token": bool(token),
        "skip_colab_secrets": skip_colab,
        "patched_modules": patched_modules,
    }


def load_qwen3_tts_model(profile: dict[str, Any]) -> Any:
    """加载 Qwen/Qwen3-TTS-12Hz-1.7B-Base（支持 attn 自动回退）。"""
    configure_huggingface_auth(tag="Cell3", verbose=False)
    import torch
    from qwen_tts import Qwen3TTSModel

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(profile.get("dtype", "bfloat16"), torch.bfloat16)
    device = profile.get("device", "cuda:0")
    attn_candidates = [profile.get("attn_implementation", "sdpa")]
    if "sdpa" not in attn_candidates:
        attn_candidates.append("sdpa")
    attn_candidates.append(None)

    t0 = time.monotonic()
    last_exc: Exception | None = None
    for attn in attn_candidates:
        kwargs: dict[str, Any] = {
            "device_map": device,
            "dtype": torch_dtype,
        }
        if attn is not None:
            kwargs["attn_implementation"] = attn
        try:
            print(
                f"🤖 [Cell3] 正在加载模型 {MODEL_ID} (device={device}, dtype={torch_dtype}, attn={attn or 'default'})...",
                flush=True,
            )
            model = Qwen3TTSModel.from_pretrained(MODEL_ID, **kwargs)
            print(f"✅ [Cell3] 模型加载完成！(耗时 {time.monotonic() - t0:.1f}s)", flush=True)
            return model
        except Exception as exc:
            last_exc = exc
            print(f"⚠️ [Cell3] 使用 attn={attn} 加载失败，尝试回退: {exc}", flush=True)

    raise RuntimeError(f"❌ 无法加载模型 {MODEL_ID}: {last_exc}") from last_exc


class RollingICLSynthesizer:
    """封装 Qwen3-TTS 跨链 Batch + 锁定声纹 Rolling ICL + 两级质检 + 自动重试止损。"""

    def __init__(
        self,
        model: Any,
        master_prompts: dict[str, Any],
        *,
        asr_verifier: LazyASRVerifier | None,
        asr_mode: str = "suspicious",
        asr_max_cer: float = 0.28,
        pin_speaker: bool = True,
        base_temperature: float = 0.65,
        top_k: int = 50,
        top_p: float = 0.95,
        repetition_penalty: float = 1.05,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.master_prompts = master_prompts
        self.asr_verifier = asr_verifier
        self.asr_mode = asr_mode
        self.asr_max_cer = asr_max_cer
        self.pin_speaker = pin_speaker
        self.base_temperature = base_temperature
        self.top_k = top_k
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.max_retries = max(1, max_retries)
        self._heterogeneous_batch_ok = True
        self._pin_logged = False

    def build_rolling_prompt(self, prev_wav: np.ndarray, sr: int, prev_text: str, role: str) -> Any:
        items = self.model.create_voice_clone_prompt(
            ref_audio=(prev_wav, sr),
            ref_text=prev_text,
            x_vector_only_mode=False,
        )
        rolling_item = items[0] if isinstance(items, list) else items
        if self.pin_speaker:
            master = self.master_prompts[role]
            rolling_item = pin_speaker_embedding_from_master(rolling_item, master)
            if not self._pin_logged:
                self._pin_logged = True
                print("🔒 [Cell3] 已启用声纹锁定 Rolling ICL（延续上段 ref_code 韵律 + 锁定主锚点 ref_spk_embedding）。", flush=True)
        return rolling_item

    def _call_generate(
        self,
        texts: list[str],
        languages: list[str],
        prompts: list[Any],
        *,
        temperature: float,
    ) -> tuple[list[np.ndarray], int]:
        max_new_tokens = calc_max_new_tokens(texts)
        gen_kwargs = {
            "temperature": temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "repetition_penalty": self.repetition_penalty,
            "max_new_tokens": max_new_tokens,
        }

        if len(texts) == 1:
            wavs, sr = self.model.generate_voice_clone(
                text=texts,
                language=languages,
                voice_clone_prompt=[prompts[0]],
                **gen_kwargs,
            )
            return [np.asarray(w, dtype=np.float32).reshape(-1) for w in wavs], int(sr)

        # 判断批次内是否共用同一 prompt 实例
        same_prompt = all(p is prompts[0] for p in prompts)
        if same_prompt:
            try:
                wavs, sr = self.model.generate_voice_clone(
                    text=texts,
                    language=languages,
                    voice_clone_prompt=[prompts[0]],
                    **gen_kwargs,
                )
                return [np.asarray(w, dtype=np.float32).reshape(-1) for w in wavs], int(sr)
            except Exception as exc:
                if "out of memory" in str(exc).lower():
                    self._clear_cuda_cache()
                return self._call_generate_sequential(texts, languages, prompts, temperature=temperature)

        # 异构滚动 prompt 跨链 Batch：优先尝试一次批量；若底层库不支持异构 ref_code 批量则平滑回退并记住
        if self._heterogeneous_batch_ok:
            try:
                wavs, sr = self.model.generate_voice_clone(
                    text=texts,
                    language=languages,
                    voice_clone_prompt=prompts,
                    **gen_kwargs,
                )
                if len(wavs) == len(texts):
                    return [np.asarray(w, dtype=np.float32).reshape(-1) for w in wavs], int(sr)
            except Exception as exc:
                msg = str(exc).lower()
                if "out of memory" in msg:
                    self._clear_cuda_cache()
                    mid = len(texts) // 2
                    w1, sr1 = self._call_generate(texts[:mid], languages[:mid], prompts[:mid], temperature=temperature)
                    w2, _ = self._call_generate(texts[mid:], languages[mid:], prompts[mid:], temperature=temperature)
                    return w1 + w2, sr1
                self._heterogeneous_batch_ok = False
                print(
                    f"ℹ️ [Cell3] 当前 qwen-tts 版本不支持异构 Rolling prompt 批量推理 ({type(exc).__name__})，"
                    "step>=1 将自动改用逐链生成（step=0 主锚点仍保持满速 Batch）。",
                    flush=True,
                )

        return self._call_generate_sequential(texts, languages, prompts, temperature=temperature)

    def _call_generate_sequential(
        self,
        texts: list[str],
        languages: list[str],
        prompts: list[Any],
        *,
        temperature: float,
    ) -> tuple[list[np.ndarray], int]:
        out_wavs: list[np.ndarray] = []
        out_sr = DEFAULT_SAMPLE_RATE
        for t, lang, p in zip(texts, languages, prompts):
            max_new_tokens = calc_max_new_tokens([t])
            wavs, sr = self.model.generate_voice_clone(
                text=[t],
                language=[lang],
                voice_clone_prompt=[p],
                temperature=temperature,
                top_k=self.top_k,
                top_p=self.top_p,
                repetition_penalty=self.repetition_penalty,
                max_new_tokens=max_new_tokens,
            )
            out_wavs.append(np.asarray(wavs[0], dtype=np.float32).reshape(-1))
            out_sr = int(sr)
        return out_wavs, out_sr

    @staticmethod
    def _clear_cuda_cache() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _evaluate_candidate(
        self,
        raw_wav: np.ndarray,
        sr: int,
        chunk: dict[str, Any],
    ) -> tuple[np.ndarray, bool, dict[str, Any], float]:
        """执行一级声学检查 + 按需二级 ASR 复检，返回 (裁剪后音频, 是否合格, qc记录, 候选综合分)。"""
        wav = trim_edge_silence(raw_wav, sr)
        ac = evaluate_chunk_acoustic(wav, sr, chunk["text"])
        rec: dict[str, Any] = {
            "acoustic_status": ac.status,
            "reasons": list(ac.reasons),
            "duration_s": round(ac.duration_s, 3),
            "cps": round(ac.cps, 2),
            "rms_db": round(ac.rms_db, 1),
            "silence_ratio": round(ac.silence_ratio, 3),
            "asr_checked": False,
            "asr_cer": None,
            "asr_text": None,
        }

        if ac.status == "fail":
            return wav, False, rec, ac.score

        need_asr = (
            self.asr_verifier is not None
            and self.asr_mode != "off"
            and (self.asr_mode == "all" or ac.status == "suspicious")
        )
        if need_asr:
            assert self.asr_verifier is not None
            ok, cer, hyp = self.asr_verifier.verify(wav, sr, chunk["text"], self.asr_max_cer)
            rec["asr_checked"] = True
            rec["asr_cer"] = round(cer, 3)
            rec["asr_text"] = hyp
            score = ac.score - cer * 80.0
            if not ok:
                rec["reasons"].append(f"asr_cer_high({cer:.2f})")
                return wav, False, rec, score
            return wav, True, rec, score

        return wav, True, rec, ac.score

    def synthesize_wave_step(
        self,
        items: list[tuple[dict[str, Any], Any, bool]],
    ) -> list[tuple[np.ndarray, int, dict[str, Any], bool]]:
        """批量合成同一波次步骤的多个链切块，并对不合格项自动单块重试与断链止损。

        参数 items: 列表元素为 (chunk_dict, prompt_item, used_rolling_bool)
        返回: 与 items 等长的 (final_wav, sr, qc_record, allow_rolling_next)
        """
        texts = [c["text"] for c, _, _ in items]
        langs = [c["language"] for c, _, _ in items]
        prompts = [p for _, p, _ in items]

        # 使用首块确定性种子发起本波次首轮批量推理
        set_generation_seed(make_chunk_seed(items[0][0]["chunk_id"], attempt=1))
        raw_wavs, sr = self._call_generate(texts, langs, prompts, temperature=self.base_temperature)

        results: list[tuple[np.ndarray, int, dict[str, Any], bool]] = []
        for (chunk, orig_prompt, used_rolling), raw_wav in zip(items, raw_wavs):
            wav, ok, rec, score = self._evaluate_candidate(raw_wav, sr, chunk)
            best_wav = wav
            best_sr = sr
            best_rec = dict(rec)
            best_score = score
            attempts = 1
            fell_back_to_master = False

            while not ok and attempts < self.max_retries:
                attempts += 1
                # 末次重试强制回退主锚点（防止上一段滚动上下文导致连续失败）
                use_master = (attempts == self.max_retries) and used_rolling
                retry_prompt = self.master_prompts[chunk["voice_role"]] if use_master else orig_prompt
                if use_master:
                    fell_back_to_master = True
                retry_temp = max(0.45, self.base_temperature - 0.08 * (attempts - 1))
                set_generation_seed(make_chunk_seed(chunk["chunk_id"], attempt=attempts))
                retry_wavs, retry_sr = self._call_generate(
                    [chunk["text"]],
                    [chunk["language"]],
                    [retry_prompt],
                    temperature=retry_temp,
                )
                r_wav, r_ok, r_rec, r_score = self._evaluate_candidate(retry_wavs[0], retry_sr, chunk)
                if r_ok or r_score > best_score:
                    best_wav = r_wav
                    best_sr = retry_sr
                    best_rec = dict(r_rec)
                    best_score = r_score
                if r_ok:
                    ok = True
                    break

            dur_s = best_wav.size / float(best_sr) if best_wav.size else 0.0
            # 只有质检合格且时长落入安全参考窗，才允许喂给链内下一段做滚动参考
            allow_rolling_next = bool(ok and MIN_ROLLING_REF_SEC <= dur_s <= MAX_ROLLING_REF_SEC)
            best_rec.update(
                {
                    "chunk_id": chunk["chunk_id"],
                    "passed": ok,
                    "attempts": attempts,
                    "used_rolling_input": used_rolling,
                    "fell_back_to_master": fell_back_to_master,
                    "allow_rolling_next": allow_rolling_next,
                    "final_status": "pass" if ok else "fallback_best",
                }
            )
            results.append((best_wav, best_sr, best_rec, allow_rolling_next))

        return results


def _write_pcm16_wav_stdlib(path: Path, arr: np.ndarray, sr: int) -> None:
    import wave

    clipped = np.clip(arr, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())


def _read_pcm16_wav_stdlib(path: Path) -> tuple[np.ndarray, int]:
    import wave

    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data.reshape(-1), int(sr)


def save_chunk_audio(wav: np.ndarray, sr: int, path_no_ext: Path) -> Path:
    """将单块音频无损保存为本地 FLAC（不可用时回退 WAV），返回实际写入路径。"""
    path_no_ext.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    try:
        import soundfile as sf

        flac_path = path_no_ext.with_suffix(".flac")
        try:
            sf.write(str(flac_path), arr, sr, format="FLAC", subtype="PCM_16")
            return flac_path
        except Exception:
            wav_path = path_no_ext.with_suffix(".wav")
            sf.write(str(wav_path), arr, sr, format="WAV", subtype="PCM_16")
            return wav_path
    except ImportError:
        wav_path = path_no_ext.with_suffix(".wav")
        _write_pcm16_wav_stdlib(wav_path, arr, sr)
        return wav_path


def load_chunk_audio(chunk_dir: Path, chunk_id: str) -> tuple[np.ndarray, int] | None:
    try:
        import soundfile as sf
    except ImportError:
        sf = None

    for ext in (".flac", ".wav"):
        cand = chunk_dir / f"{chunk_id}{ext}"
        if cand.is_file() and cand.stat().st_size > 44:
            try:
                if sf is not None:
                    data, sr = sf.read(str(cand), dtype="float32")
                    return np.asarray(data, dtype=np.float32).reshape(-1), int(sr)
                if ext == ".wav":
                    return _read_pcm16_wav_stdlib(cand)
            except Exception:
                continue
    return None


def sync_chapter_checkpoint_to_drive(local_ch_dir: Path, drive_ckpt_tar: Path) -> None:
    """将当前章已完成的本地音频切块与 QC 状态打包为单份 tar 原子同步到 Google Drive。"""
    drive_ckpt_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_local_tar = local_ch_dir.parent / f".{local_ch_dir.name}.ckpt.tar"
    tmp_local_tar.unlink(missing_ok=True)
    with tarfile.open(tmp_local_tar, "w") as tf:
        for p in sorted(local_ch_dir.iterdir()):
            if p.is_file() and p.suffix in (".flac", ".wav", ".json"):
                tf.add(p, arcname=p.name)
    drive_tmp = drive_ckpt_tar.with_suffix(".tar.uploading")
    shutil.copy2(tmp_local_tar, drive_tmp)
    drive_tmp.replace(drive_ckpt_tar)
    tmp_local_tar.unlink(missing_ok=True)


def restore_chapter_checkpoint_from_drive(drive_ckpt_tar: Path, local_ch_dir: Path) -> dict[str, dict[str, Any]]:
    """如存在未完成章节的 Drive 检查点包，解压到本地高速盘并恢复 QC 状态。"""
    local_ch_dir.mkdir(parents=True, exist_ok=True)
    qc_map: dict[str, dict[str, Any]] = {}
    if drive_ckpt_tar.is_file() and drive_ckpt_tar.stat().st_size > 0:
        try:
            with tarfile.open(drive_ckpt_tar, "r") as tf:
                for member in tf.getmembers():
                    if member.isfile() and "/" not in member.name and ".." not in member.name:
                        try:
                            tf.extract(member, path=local_ch_dir, filter="data")
                        except TypeError:
                            tf.extract(member, path=local_ch_dir)
            print(f"♻️ [Cell3] 已从云盘恢复章内检查点: {drive_ckpt_tar.name}", flush=True)
        except Exception as exc:
            print(f"⚠️ [Cell3] 云盘检查点解压异常，将从头合成该章: {exc}", flush=True)

    qc_file = local_ch_dir / "chapter_qc.json"
    if qc_file.is_file():
        try:
            data = json.loads(qc_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                qc_map = data
        except Exception:
            pass
    return qc_map


def probe_valid_audio_duration(audio_path: Path) -> float:
    if not audio_path.is_file() or audio_path.stat().st_size < 1024:
        return 0.0
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return 0.0
    try:
        dur = float(res.stdout.strip())
        return dur if dur > 0.1 else 0.0
    except ValueError:
        return 0.0


def stitch_chapter_wav(
    chunks: list[dict[str, Any]],
    local_ch_dir: Path,
    out_wav_path: Path,
) -> tuple[int, float]:
    """按顺序拼接整章音频（8ms 微淡入淡出 + 语义分级停顿 + 章节首尾留白）。"""
    parts: list[np.ndarray] = []
    sr = DEFAULT_SAMPLE_RATE
    lead_silence_added = False

    for idx, ch_item in enumerate(chunks):
        loaded = load_chunk_audio(local_ch_dir, ch_item["chunk_id"])
        if loaded is None:
            raise FileNotFoundError(f"❌ 拼接章节时缺少切块音频: {ch_item['chunk_id']}")
        wav, cur_sr = loaded
        if not lead_silence_added:
            sr = cur_sr
            parts.append(np.zeros(int(sr * 0.45), dtype=np.float32))
            lead_silence_added = True
        elif cur_sr != sr and wav.size > 0:
            new_len = max(1, int(round(wav.size * sr / float(cur_sr))))
            wav = np.interp(
                np.linspace(0.0, 1.0, new_len, endpoint=False),
                np.linspace(0.0, 1.0, wav.size, endpoint=False),
                wav,
            ).astype(np.float32)

        parts.append(apply_micro_fades(wav, sr, fade_ms=8.0))
        if idx < len(chunks) - 1:
            pause_ms = int(ch_item.get("pause_after_ms", 350))
            if pause_ms > 0:
                parts.append(np.zeros(int(sr * (pause_ms / 1000.0)), dtype=np.float32))

    parts.append(np.zeros(int(sr * 1.1), dtype=np.float32))
    full_audio = np.concatenate(parts) if parts else np.zeros(int(sr * 0.5), dtype=np.float32)
    # 防溢出温和限幅（保留足够动态余量给 loudnorm）
    peak = float(np.max(np.abs(full_audio))) if full_audio.size else 0.0
    if peak > 0.98:
        full_audio = full_audio * (0.98 / peak)

    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import soundfile as sf

        sf.write(str(out_wav_path), full_audio, sr, format="WAV", subtype="PCM_16")
    except ImportError:
        _write_pcm16_wav_stdlib(out_wav_path, full_audio, sr)
    return sr, full_audio.size / float(sr)


def master_wav_to_m4a(
    src_wav: Path,
    dst_m4a: Path,
    *,
    target_lufs: float = -16.0,
    bitrate: str = "80k",
) -> float:
    """两遍 EBU R128 响度标准化 + AAC .m4a 压制（Pass1 解析异常自动回退单遍），返回校验后时长。"""
    dst_m4a.parent.mkdir(parents=True, exist_ok=True)
    tmp_m4a = dst_m4a.with_suffix(".tmp.m4a")
    tmp_m4a.unlink(missing_ok=True)

    # Pass 1: 测量整章响度统计
    p1_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-i",
        str(src_wav),
        "-af",
        f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11:print_format=json",
        "-f",
        "null",
        "-",
    ]
    p1 = subprocess.run(p1_cmd, capture_output=True, text=True, check=False)
    af_pass2 = f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11"

    m = re.search(r"\{\s*\"input_i\".*?\}", p1.stderr, re.DOTALL)
    if p1.returncode == 0 and m:
        try:
            stats = json.loads(m.group(0))
            # 确保测量值均为有限数值（纯静音等极端情况会返回 -inf）
            vals = [stats[k] for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")]
            if all(math.isfinite(float(v)) for v in vals):
                af_pass2 = (
                    f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11:linear=true:"
                    f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                    f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
                    f"offset={stats['target_offset']}"
                )
        except Exception:
            pass

    p2_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_wav),
        "-af",
        af_pass2,
        "-ac",
        "1",
        "-ar",
        "24000",
        "-c:a",
        "aac",
        "-b:a",
        bitrate,
        "-movflags",
        "+faststart",
        str(tmp_m4a),
    ]
    subprocess.run(p2_cmd, check=True)
    dur = probe_valid_audio_duration(tmp_m4a)
    if dur <= 0.1:
        tmp_m4a.unlink(missing_ok=True)
        raise RuntimeError(f"❌ 压制后的 .m4a 校验失败: {dst_m4a}")
    tmp_m4a.replace(dst_m4a)
    return dur


def group_chunks_into_chains(chunks: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    chains: list[list[dict[str, Any]]] = []
    cur_id = None
    cur_list: list[dict[str, Any]] = []
    for ck in chunks:
        cid = ck["chain_id"]
        if cid != cur_id:
            if cur_list:
                chains.append(cur_list)
            cur_id = cid
            cur_list = [ck]
        else:
            cur_list.append(ck)
    if cur_list:
        chains.append(cur_list)
    return chains


def process_chapter(
    chapter: dict[str, Any],
    *,
    synthesizer: RollingICLSynthesizer,
    batch_size: int,
    local_job_dir: Path,
    drive_job_dir: Path,
    preview_mode: bool,
    force_rerun: bool,
) -> dict[str, Any]:
    """合成、质检、断点同步并压制单个章节，返回该章汇总指标。"""
    ch_idx = int(chapter["chapter_idx"])
    ch_id = chapter["chapter_id"]
    ch_title = chapter["title"]
    chunks = chapter["chunks"]

    if preview_mode:
        drive_out_m4a = drive_job_dir / "preview" / f"{sanitize_filename(drive_job_dir.name)}_preview.m4a"
        drive_qc_json = drive_job_dir / "preview" / "preview.qc.json"
    else:
        drive_out_m4a = drive_job_dir / "chapters" / chapter_m4a_filename(ch_idx, ch_title)
        drive_qc_json = drive_job_dir / "chapters" / f"{ch_id}.qc.json"

    drive_ckpt_tar = drive_job_dir / "checkpoints" / f"{ch_id}.tar"
    local_ch_dir = local_job_dir / ch_id

    if force_rerun:
        drive_out_m4a.unlink(missing_ok=True)
        drive_qc_json.unlink(missing_ok=True)
        drive_ckpt_tar.unlink(missing_ok=True)
        shutil.rmtree(local_ch_dir, ignore_errors=True)

    # 已完成且校验通过的章节直接跳过
    existing_dur = probe_valid_audio_duration(drive_out_m4a)
    if existing_dur > 0.1:
        print(f"✅ [Cell3] 跳过已完成章节 [{ch_id}] {ch_title} ({existing_dur:.1f}s)", flush=True)
        if drive_qc_json.is_file():
            try:
                return json.loads(drive_qc_json.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "chapter_idx": ch_idx,
            "chapter_id": ch_id,
            "title": ch_title,
            "m4a_path": str(drive_out_m4a),
            "duration_s": round(existing_dur, 2),
            "skipped": True,
        }

    ch_t0 = time.monotonic()
    qc_map = restore_chapter_checkpoint_from_drive(drive_ckpt_tar, local_ch_dir)
    chains = group_chunks_into_chains(chunks)
    total_chunks = len(chunks)
    done_chunks = sum(1 for c in chunks if load_chunk_audio(local_ch_dir, c["chunk_id"]) is not None)

    print(
        f"\n🚀 [Cell3] 开始章节 [{ch_id}] {ch_title} | {chapter['char_count']:,} 字 | "
        f"{total_chunks} 块 ({len(chains)} 条滚动链) | 已恢复 {done_chunks}/{total_chunks} 块 | Batch={batch_size}",
        flush=True,
    )

    chains_since_sync = 0
    for wave_start in range(0, len(chains), batch_size):
        wave_chains = chains[wave_start : wave_start + batch_size]
        # 记录本波次中每条链的上一步音频与是否允许滚动
        chain_state: list[dict[str, Any]] = [
            {"prev_wav": None, "prev_sr": DEFAULT_SAMPLE_RATE, "prev_text": "", "allow_rolling": False}
            for _ in wave_chains
        ]
        max_steps = max(len(c) for c in wave_chains)
        wave_touched = False

        for step in range(max_steps):
            pending: list[tuple[int, dict[str, Any], Any, bool]] = []
            for local_i, chain in enumerate(wave_chains):
                if step >= len(chain):
                    continue
                ck = chain[step]
                loaded = load_chunk_audio(local_ch_dir, ck["chunk_id"])
                if loaded is not None:
                    # 断点恢复：加载已有音频供下一步滚动参考
                    wav_prev, sr_prev = loaded
                    prev_qc = qc_map.get(ck["chunk_id"], {})
                    allow_next = bool(prev_qc.get("allow_rolling_next", MIN_ROLLING_REF_SEC <= (wav_prev.size / float(sr_prev)) <= MAX_ROLLING_REF_SEC))
                    chain_state[local_i] = {
                        "prev_wav": wav_prev,
                        "prev_sr": sr_prev,
                        "prev_text": ck["text"],
                        "allow_rolling": allow_next,
                    }
                    continue

                st = chain_state[local_i]
                use_rolling = step > 0 and st["allow_rolling"] and st["prev_wav"] is not None
                if use_rolling:
                    prompt_item = synthesizer.build_rolling_prompt(
                        st["prev_wav"], st["prev_sr"], st["prev_text"], ck["voice_role"]
                    )
                else:
                    prompt_item = synthesizer.master_prompts[ck["voice_role"]]
                pending.append((local_i, ck, prompt_item, use_rolling))

            if not pending:
                continue

            wave_touched = True
            # 若本步全用主锚点（step==0），按 voice_role 分组确保批次内共享同一主锚点满速 Batch
            if all(not u for _, _, _, u in pending):
                role_groups: dict[str, list[tuple[int, dict[str, Any], Any, bool]]] = {}
                for entry in pending:
                    role_groups.setdefault(entry[1]["voice_role"], []).append(entry)
                sub_batches = list(role_groups.values())
            else:
                sub_batches = [pending]

            for sub in sub_batches:
                synth_in = [(ck, p, u) for _, ck, p, u in sub]
                synth_out = synthesizer.synthesize_wave_step(synth_in)
                for (local_i, ck, _, _), (wav, sr, qc_rec, allow_next) in zip(sub, synth_out):
                    save_chunk_audio(wav, sr, local_ch_dir / ck["chunk_id"])
                    qc_map[ck["chunk_id"]] = qc_rec
                    done_chunks += 1
                    chain_state[local_i] = {
                        "prev_wav": wav,
                        "prev_sr": sr,
                        "prev_text": ck["text"],
                        "allow_rolling": allow_next,
                    }
                    if not qc_rec["passed"]:
                        print(
                            f"⚠️ [QC] {ck['chunk_id']} 经 {qc_rec['attempts']} 次重试仍未全达标 "
                            f"(reasons={qc_rec['reasons']})，已采用最优候选并断链回退主锚点。",
                            flush=True,
                        )

        if wave_touched:
            (local_ch_dir / "chapter_qc.json").write_text(
                json.dumps(qc_map, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            chains_since_sync += len(wave_chains)
            elapsed = time.monotonic() - ch_t0
            print(
                f"   ⏳ [{ch_id}] 进度 {done_chunks}/{total_chunks} 块 ({done_chunks * 100.0 / max(1, total_chunks):.1f}%) | "
                f"累计耗时 {elapsed:.1f}s",
                flush=True,
            )
            if not preview_mode and chains_since_sync >= CHECKPOINT_EVERY_CHAINS and done_chunks < total_chunks:
                sync_chapter_checkpoint_to_drive(local_ch_dir, drive_ckpt_tar)
                chains_since_sync = 0
                print(f"💾 [Cell3] 已同步章内增量检查点到云盘: {drive_ckpt_tar.name}", flush=True)

    # 拼接整章并做两遍 EBU R128 响度标准化 + AAC 压制
    stitched_wav = local_ch_dir / f"{ch_id}_stitched.wav"
    local_m4a = local_ch_dir / f"{ch_id}.m4a"
    _, raw_dur = stitch_chapter_wav(chunks, local_ch_dir, stitched_wav)
    final_dur = master_wav_to_m4a(
        stitched_wav,
        local_m4a,
        target_lufs=TARGET_LUFS,
        bitrate=AUDIO_BITRATE,
    )

    # 原子写入 Google Drive
    drive_out_m4a.parent.mkdir(parents=True, exist_ok=True)
    drive_tmp = drive_out_m4a.with_suffix(".m4a.uploading")
    shutil.copy2(local_m4a, drive_tmp)
    drive_tmp.replace(drive_out_m4a)

    # 汇总本章质检报告并落盘
    records = [qc_map.get(c["chunk_id"], {}) for c in chunks]
    asr_checked = sum(1 for r in records if r.get("asr_checked"))
    retried = sum(1 for r in records if int(r.get("attempts", 1)) > 1)
    fallbacks = [r for r in records if r.get("final_status") == "fallback_best"]
    synth_elapsed = time.monotonic() - ch_t0
    rtf = synth_elapsed / max(final_dur, 0.1)

    chapter_summary = {
        "chapter_idx": ch_idx,
        "chapter_id": ch_id,
        "title": ch_title,
        "m4a_path": str(drive_out_m4a),
        "char_count": chapter["char_count"],
        "chunk_count": total_chunks,
        "raw_duration_s": round(raw_dur, 2),
        "duration_s": round(final_dur, 2),
        "synth_elapsed_s": round(synth_elapsed, 2),
        "rtf": round(rtf, 3),
        "asr_checked_chunks": asr_checked,
        "retried_chunks": retried,
        "fallback_chunks": len(fallbacks),
        "fallback_details": [
            {
                "chunk_id": r.get("chunk_id"),
                "reasons": r.get("reasons"),
                "asr_cer": r.get("asr_cer"),
            }
            for r in fallbacks
        ],
        "skipped": False,
    }
    drive_qc_json.parent.mkdir(parents=True, exist_ok=True)
    drive_qc_json.write_text(json.dumps(chapter_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 章节 .m4a 已校验上云，自动清理云盘临时检查点与本地零散切块省空间
    drive_ckpt_tar.unlink(missing_ok=True)
    shutil.rmtree(local_ch_dir, ignore_errors=True)

    print(
        f"🎉 [Cell3] 章节完成 [{ch_id}] {ch_title} -> {drive_out_m4a.name} | "
        f"音频 {final_dur / 60.0:.1f} 分钟 | 耗时 {synth_elapsed:.1f}s (RTF={rtf:.2f}) | "
        f"重试={retried} 块 | ASR复检={asr_checked} 块 | 兜底={len(fallbacks)} 块",
        flush=True,
    )
    return chapter_summary


def main() -> None:
    t0 = time.monotonic()
    plan_file = JOB_DIR / ("preview_plan.json" if PREVIEW_MODE else "book_plan.json")
    if not plan_file.is_file():
        raise FileNotFoundError(f"❌ 找不到规划文件: {plan_file}，请先运行 Cell2.py。")

    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    chapters = plan["chapters"]
    valid_indices = {int(c["chapter_idx"]) for c in chapters}

    rerun_set = parse_chapter_selection(RERUN_CHAPTERS, valid_indices) if RERUN_CHAPTERS else set()
    if PREVIEW_MODE:
        target_indices = valid_indices
    elif CHAPTER_SELECTION:
        target_indices = parse_chapter_selection(CHAPTER_SELECTION, valid_indices) | rerun_set
    elif rerun_set:
        target_indices = rerun_set
    else:
        target_indices = valid_indices

    target_chapters = [c for c in chapters if int(c["chapter_idx"]) in target_indices]
    if not target_chapters:
        raise ValueError("❌ 未匹配任何需要合成的章节。")

    profile = load_env_profile()
    batch_size = BATCH_SIZE_ENV if BATCH_SIZE_ENV > 0 else int(profile.get("recommended_batch_size", 4))
    batch_size = max(1, batch_size)

    print(
        f"⚙️ [Cell3] GPU={profile.get('gpu_name')} | Batch={batch_size} | "
        f"pin_speaker={PIN_SPEAKER_EMBEDDING} | temp={BASE_TEMPERATURE} | "
        f"asr_mode={ASR_MODE} | bitrate={AUDIO_BITRATE} | lufs={TARGET_LUFS}",
        flush=True,
    )

    configure_huggingface_auth(tag="Cell3", verbose=True)
    model = load_qwen3_tts_model(profile)

    # 预计算双音色主锚点 VoiceClonePromptItem
    master_prompts: dict[str, Any] = {}
    voices = plan["voices"]
    for role in ("narrator", "secondary"):
        vinfo = voices.get(role)
        if not vinfo:
            continue
        p_items = model.create_voice_clone_prompt(
            ref_audio=vinfo["processed_wav"],
            ref_text=vinfo["ref_text"],
            x_vector_only_mode=False,
        )
        master_prompts[role] = p_items[0] if isinstance(p_items, list) else p_items
        print(f"🎯 [Cell3] 主锚点 Prompt 就绪 [{role}]: {vinfo['voice_name']}", flush=True)

    if "secondary" not in master_prompts:
        master_prompts["secondary"] = master_prompts["narrator"]

    asr_verifier = (
        LazyASRVerifier(ASR_MODEL_SIZE, ASR_DEVICE, ASR_COMPUTE_TYPE) if ASR_MODE != "off" else None
    )
    synthesizer = RollingICLSynthesizer(
        model,
        master_prompts,
        asr_verifier=asr_verifier,
        asr_mode=ASR_MODE,
        asr_max_cer=ASR_MAX_CER,
        pin_speaker=PIN_SPEAKER_EMBEDDING,
        base_temperature=BASE_TEMPERATURE,
        top_k=TOP_K,
        top_p=TOP_P,
        repetition_penalty=REPETITION_PENALTY,
        max_retries=MAX_RETRIES,
    )

    local_job_dir = LOCAL_WORK_ROOT / sanitize_filename(JOB_DIR.name)
    local_job_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    for ch in target_chapters:
        ch_idx = int(ch["chapter_idx"])
        res = process_chapter(
            ch,
            synthesizer=synthesizer,
            batch_size=batch_size,
            local_job_dir=local_job_dir,
            drive_job_dir=JOB_DIR,
            preview_mode=PREVIEW_MODE,
            force_rerun=(ch_idx in rerun_set) or PREVIEW_MODE,
        )
        summaries.append(res)

    total_audio_min = sum(s.get("duration_s", 0.0) for s in summaries) / 60.0
    print(
        f"\n✅ [Cell3] 目标章节全部合成完毕 ({len(summaries)} 章 | 累计音频 {total_audio_min:.1f} 分钟 | "
        f"总耗时 {time.monotonic() - t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
