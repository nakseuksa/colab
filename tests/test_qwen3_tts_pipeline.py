"""Comprehensive unit and integration tests for colab/qwen3_tts pipeline."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import io
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TTS_DIR = REPO_ROOT / "qwen3_tts"


def load_module(mod_name: str, rel_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def write_synthetic_speech_wav(
    path: Path,
    duration_s: float,
    sr: int = 24000,
    freq_hz: float = 220.0,
    amplitude: float = 0.25,
    lead_silence_s: float = 0.0,
    tail_silence_s: float = 0.0,
) -> np.ndarray:
    """Create a realistic modulated synthetic waveform with optional edge silence."""
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    # Amplitude-modulated multi-harmonic tone mimics syllable energy envelope
    envelope = 0.65 + 0.35 * np.sin(2.0 * math.pi * 4.0 * t)
    sig = amplitude * envelope * (
        0.7 * np.sin(2.0 * math.pi * freq_hz * t)
        + 0.3 * np.sin(2.0 * math.pi * (freq_hz * 2.0) * t)
    )
    parts = []
    if lead_silence_s > 0:
        parts.append(np.zeros(int(sr * lead_silence_s), dtype=np.float32))
    parts.append(sig.astype(np.float32))
    if tail_silence_s > 0:
        parts.append(np.zeros(int(sr * tail_silence_s), dtype=np.float32))
    full = np.concatenate(parts)

    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(full, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return full


def create_minimal_png(path: Path) -> None:
    """Create a valid 16x16 solid PNG using ffmpeg or raw stdlib zlib."""
    import zlib

    width, height = 16, 16
    raw_rows = b"".join(b"\x00" + b"\x20\x60\xa0" * width for _ in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw_rows)) + chunk(b"IEND", b"")
    path.write_bytes(png)


class TestCell1HardwareProfile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell1 = load_module("qwen3_tts_cell1", TTS_DIR / "Cell1.py")

    def test_gpu_recommendations(self):
        t4 = self.cell1.recommend_hardware_profile(
            cuda_available=True, gpu_name="Tesla T4", vram_gb=15.0, compute_capability=(7, 5), flash_attn_installed=False
        )
        self.assertEqual(t4["dtype"], "float16")
        self.assertEqual(t4["attn_implementation"], "sdpa")
        self.assertEqual(t4["recommended_batch_size"], 2)
        self.assertEqual(t4["asr_device"], "cpu")

        l4 = self.cell1.recommend_hardware_profile(
            cuda_available=True, gpu_name="NVIDIA L4", vram_gb=22.5, compute_capability=(8, 9), flash_attn_installed=False
        )
        self.assertEqual(l4["dtype"], "bfloat16")
        self.assertEqual(l4["attn_implementation"], "sdpa")
        self.assertEqual(l4["recommended_batch_size"], 6)

        h100 = self.cell1.recommend_hardware_profile(
            cuda_available=True, gpu_name="NVIDIA H100 80GB HBM3", vram_gb=80.0, compute_capability=(9, 0), flash_attn_installed=True
        )
        self.assertEqual(h100["dtype"], "bfloat16")
        self.assertEqual(h100["attn_implementation"], "flash_attention_2")
        self.assertEqual(h100["recommended_batch_size"], 10)

        cpu = self.cell1.recommend_hardware_profile(
            cuda_available=False, gpu_name="CPU", vram_gb=0.0, compute_capability=None, flash_attn_installed=False
        )
        self.assertEqual(cpu["device"], "cpu")
        self.assertEqual(cpu["dtype"], "float32")
        self.assertEqual(cpu["recommended_batch_size"], 1)


class TestCell2StrictCleaningAndPlanning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell2 = load_module("qwen3_tts_cell2", TTS_DIR / "Cell2.py")

    def test_markdown_strict_pure_prose_extraction_and_normalization(self):
        img_line = "!" + "[工业产值折线图](images/fig1.png)"
        md = (
            "# 现代经济史导论\n\n"
            "## 第一章 工业革命的起源\n\n"
            "1949-1976年间，全球 GDP 增长了 20%-30%（见图1-1）[1]①，气温升高约 1.5℃。详情见 https://example.com/data 。\n\n"
            f"{img_line}\n"
            "图1-1 工业产值变化趋势\n"
            "资料来源：国家统计局\n\n"
            "| 年份 | 产值 | 增长率 |\n"
            "| --- | --- | --- |\n"
            "| 1950 | 100 | 5% |\n\n"
            "$$E = mc^2$$\n\n"
            "```python\n"
            "def compute_gdp(x):\n"
            "    return x * 2\n"
            "```\n\n"
            "> 历史不会简单重复，但总是押着相同的韵脚。——马克·吐温[^2]\n\n"
            "[^2]: 这是一条应被静默剔除的脚注。\n\n"
            "### 第一节 技术与制度\n\n"
            "制度变迁决定了长期经济增长的轨道，其中 `Transformer` 架构也成为当代技术浪潮的缩影。\n\n"
            "## 参考文献\n\n"
            "[1] North, D. Institutions, Institutional Change and Economic Performance[M]. 1990.\n"
        )
        chapters = self.cell2.parse_markdown_to_chapters(md, default_title="测试书")
        self.assertEqual(len(chapters), 1)
        ch = chapters[0]
        self.assertEqual(ch.title, "第一章 工业革命的起源")

        all_text = "\n".join(b.text for b in ch.blocks)
        # Verified retained & normalized prose
        self.assertIn("1949至1976年间", all_text)
        self.assertIn("20%到30%", all_text)
        self.assertIn("1.5摄氏度", all_text)
        self.assertIn("Transformer", all_text)
        self.assertIn("历史不会简单重复", all_text)

        # Verified strict stripping of non-prose artifacts
        self.assertNotIn("见图1-1", all_text)
        self.assertNotIn("工业产值变化趋势", all_text)
        self.assertNotIn("国家统计局", all_text)
        self.assertNotIn("compute_gdp", all_text)
        self.assertNotIn("mc^2", all_text)
        self.assertNotIn("1950", all_text)
        self.assertNotIn("example.com", all_text)
        self.assertNotIn("静默剔除的脚注", all_text)
        self.assertNotIn("North, D.", all_text)

        # Verify block types map cleanly to heading / body / quote
        types = [b.block_type for b in ch.blocks]
        self.assertEqual(types, ["heading", "body", "quote", "heading", "body"])

        # Plan with dual voices & rolling window K=2
        plan = self.cell2.build_rolling_plan_for_chapter(
            1,
            ch,
            has_secondary_voice=True,
            min_chars=20,
            target_chars=50,
            max_chars=80,
            rolling_window=2,
            force_language="auto",
        )
        chunks = plan["chunks"]
        # Heading and quote must use secondary voice; body uses narrator
        for ck in chunks:
            if ck["block_type"] in ("heading", "quote"):
                self.assertEqual(ck["voice_role"], "secondary")
            else:
                self.assertEqual(ck["voice_role"], "narrator")
        # Smart language: chunks with GDP/Transformer get Auto, pure Chinese gets Chinese
        langs = {ck["text"]: ck["language"] for ck in chunks}
        self.assertTrue(any(lang == "Auto" for t, lang in langs.items() if "GDP" in t or "Transformer" in t))
        self.assertTrue(any(lang == "Chinese" for t, lang in langs.items() if "历史不会简单重复" in t))

    def test_rolling_window_reset_and_dual_voice_fallback(self):
        long_para = "。".join(f"这是第{i}个用于测试滚动窗口切分的完整中文非虚构句子内容" for i in range(1, 16)) + "。"
        ch = self.cell2.RawChapter(
            title="第一章",
            blocks=[
                self.cell2.ProseBlock("heading", "第一章", heading_level=1),
                self.cell2.ProseBlock("body", long_para, heading_level=0),
            ],
        )
        plan = self.cell2.build_rolling_plan_for_chapter(
            1,
            ch,
            has_secondary_voice=False,
            min_chars=30,
            target_chars=65,
            max_chars=90,
            rolling_window=3,
            force_language="auto",
        )
        # All voices fallback to narrator when has_secondary_voice=False
        self.assertTrue(all(ck["voice_role"] == "narrator" for ck in plan["chunks"]))
        # Chain position must never exceed rolling_window - 1
        self.assertTrue(all(0 <= ck["chain_pos"] < 3 for ck in plan["chunks"]))
        # Body chunks should form chains with chain_pos > 0 (actual rolling)
        self.assertTrue(any(ck["chain_pos"] == 2 for ck in plan["chunks"]))

    def test_epub_parsing_cover_extraction_and_skip_appendix(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            epub_path = td_path / "sample.epub"
            cover_png = td_path / "src_cover.png"
            create_minimal_png(cover_png)

            container_xml = """<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>
</container>"""
            opf_xml = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="2.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>文明的逻辑</dc:title>
    <dc:creator>测试作者</dc:creator>
    <meta name="cover" content="cover-img"/>
  </metadata>
  <manifest>
    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>
    <item id="cover-img" href="images/cover.png" media-type="image/png"/>
    <item id="ch1" href="text/ch1.xhtml" media-type="application/xhtml+xml"/>
    <item id="bib" href="text/bib.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine toc="ncx">
    <itemref idref="ch1"/>
    <itemref idref="bib"/>
  </spine>
</package>"""
            ncx_xml = """<?xml version="1.0" encoding="utf-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/">
  <navMap>
    <navPoint id="n1"><navLabel><text>第一章 制度演进</text></navLabel><content src="text/ch1.xhtml"/></navPoint>
    <navPoint id="n2"><navLabel><text>参考文献</text></navLabel><content src="text/bib.xhtml"/></navPoint>
  </navMap>
</ncx>"""
            ch1_html = """<html><body>
<h1>第一章 制度演进</h1>
<p>早期的商业契约推动了跨区域贸易的扩张。<sup class="footnote">1</sup></p>
<table><tr><td>应忽略的表格数据</td></tr></table>
<blockquote><p>信用是现代金融体系的基石。</p></blockquote>
</body></html>"""
            bib_html = """<html><body><h1>参考文献</h1><p>[1] Smith, A. Wealth of Nations. 1776.</p></body></html>"""

            with zipfile.ZipFile(epub_path, "w") as zf:
                zf.writestr("META-INF/container.xml", container_xml)
                zf.writestr("OEBPS/content.opf", opf_xml)
                zf.writestr("OEBPS/toc.ncx", ncx_xml)
                zf.writestr("OEBPS/images/cover.png", cover_png.read_bytes())
                zf.writestr("OEBPS/text/ch1.xhtml", ch1_html)
                zf.writestr("OEBPS/text/bib.xhtml", bib_html)

            chapters, meta = self.cell2.parse_epub_to_chapters(epub_path, td_path / "out")
            self.assertEqual(meta["title"], "文明的逻辑")
            self.assertEqual(meta["author"], "测试作者")
            self.assertTrue(meta["cover_path"] and Path(meta["cover_path"]).is_file())
            self.assertEqual(len(chapters), 1)
            self.assertEqual(chapters[0].title, "第一章 制度演进")
            joined = " ".join(b.text for b in chapters[0].blocks)
            self.assertIn("商业契约", joined)
            self.assertIn("信用是现代金融体系的基石", joined)
            self.assertNotIn("应忽略的表格数据", joined)

    def test_preview_slicing_includes_quote_from_later_chapter(self):
        ch1 = self.cell2.RawChapter("第一章", [self.cell2.ProseBlock("heading", "第一章", 1), self.cell2.ProseBlock("body", "这是第一章的正文内容。" * 20)])
        ch2 = self.cell2.RawChapter("第二章", [self.cell2.ProseBlock("quote", "这是来自第二章的经典引言。")])
        sliced = self.cell2.slice_preview_chapters([ch1, ch2], max_chars=100)
        self.assertEqual(len(sliced), 1)
        self.assertTrue(any(b.block_type == "quote" for b in sliced[0].blocks))

    def test_txt_pseudo_chapter_splitting_for_huge_headingless_text(self):
        big_txt = "\n\n".join(["这是一个没有章节标题的超长段落正文内容用于验证均衡伪分章逻辑。" * 15] * 120)
        chapters = self.cell2.parse_txt_to_chapters(big_txt, default_title="长书")
        self.assertGreaterEqual(len(chapters), 2)

    @unittest.skipIf(shutil.which("ffmpeg") is None, "ffmpeg not installed")
    def test_preprocess_reference_audio_trims_edge_silence(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "raw.wav"
            dst = Path(td) / "clean.wav"
            write_synthetic_speech_wav(src, duration_s=4.0, lead_silence_s=1.5, tail_silence_s=1.5)
            dur = self.cell2.preprocess_reference_audio(src, dst)
            self.assertTrue(dst.is_file())
            self.assertGreater(dur, 3.4)
            self.assertLess(dur, 4.8)


@dataclasses.dataclass
class FakePromptItem:
    ref_code: np.ndarray
    ref_spk_embedding: np.ndarray
    ref_text: str


class FakeQwen3Model:
    """Mock Qwen3TTSModel simulating voice cloning, rolling prompts, and configurable bad takes."""

    def __init__(self, *, fail_hetero_batch: bool = False, bad_chunk_ids: set[str] | None = None):
        self.fail_hetero_batch = fail_hetero_batch
        self.bad_chunk_ids = set(bad_chunk_ids or ())
        self.calls: list[dict[str, Any]] = []
        self.rolling_created: list[FakePromptItem] = []

    def create_voice_clone_prompt(self, *, ref_audio, ref_text: str, x_vector_only_mode: bool = False):
        # Distinct embedding per call to verify pinning overrides rolling embedding with master
        if isinstance(ref_audio, tuple):
            wav, _sr = ref_audio
            code = np.ones((max(2, len(wav) // 2000), 8), dtype=np.int32)
            emb = np.full((16,), 9.9, dtype=np.float32)  # drifted embedding if NOT pinned
            item = FakePromptItem(ref_code=code, ref_spk_embedding=emb, ref_text=ref_text)
            self.rolling_created.append(item)
            return [item]
        tag = 1.0 if "narrator" in str(ref_audio) else 2.0
        return [FakePromptItem(ref_code=np.zeros((10, 8), dtype=np.int32), ref_spk_embedding=np.full((16,), tag, dtype=np.float32), ref_text=ref_text)]

    def generate_voice_clone(self, *, text, language, voice_clone_prompt, **kwargs):
        texts = [text] if isinstance(text, str) else list(text)
        prompts = voice_clone_prompt if isinstance(voice_clone_prompt, list) else [voice_clone_prompt]
        if self.fail_hetero_batch and len(texts) > 1 and len({p.ref_code.shape[0] for p in prompts}) > 1:
            raise RuntimeError("mock heterogeneous ref_code batch mismatch")

        self.calls.append({"texts": texts, "prompts": prompts, "temperature": kwargs.get("temperature")})
        sr = 24000
        out_wavs = []
        for idx, t in enumerate(texts):
            # Target ~4.0 chars/sec realistic speech duration
            eff = max(8, len(t))
            dur = eff / 4.0
            if any(marker in t for marker in self.bad_chunk_ids):
                # Borderline very slow speech triggers suspicious -> Tier-2 ASR check
                dur = eff / 1.9
            samples = int(sr * dur)
            grid = np.linspace(0.0, dur, samples, endpoint=False, dtype=np.float32)
            env = 0.65 + 0.35 * np.sin(2.0 * math.pi * 4.0 * grid)
            wav = (0.22 * env * np.sin(2.0 * math.pi * 240.0 * grid)).astype(np.float32)
            out_wavs.append(wav)
        return out_wavs, sr


class FakeASRVerifier:
    def __init__(self, bad_markers: set[str] | None = None):
        self.bad_markers = set(bad_markers or ())
        self.checked_texts: list[str] = []

    def verify(self, wav: np.ndarray, sr: int, target_text: str, max_cer: float):
        self.checked_texts.append(target_text)
        if any(m in target_text for m in self.bad_markers):
            return False, 0.85, "完全错乱的幻觉输出"
        return True, 0.04, target_text


class TestCell3AndCell4EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell3 = load_module("qwen3_tts_cell3", TTS_DIR / "Cell3.py")
        cls.cell4 = load_module("qwen3_tts_cell4", TTS_DIR / "Cell4.py")

    def test_acoustic_qc_and_cer_scoring(self):
        sr = 24000
        text = "制度演进与经济增长之间存在着紧密的历史因果联系。"  # 23 chars
        # Good ~5.5s audio (cps ~ 4.2)
        t = np.linspace(0.0, 5.5, int(sr * 5.5), endpoint=False, dtype=np.float32)
        good_wav = (0.2 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
        res_good = self.cell3.evaluate_chunk_acoustic(good_wav, sr, text)
        self.assertEqual(res_good.status, "pass")

        # Near-silent audio fails immediately
        silent_wav = np.zeros(int(sr * 5.0), dtype=np.float32)
        res_sil = self.cell3.evaluate_chunk_acoustic(silent_wav, sr, text)
        self.assertEqual(res_sil.status, "fail")

        # Very fast skipped audio fails
        fast_wav = good_wav[: int(sr * 1.5)]
        res_fast = self.cell3.evaluate_chunk_acoustic(fast_wav, sr, text)
        self.assertEqual(res_fast.status, "fail")

        # CER tolerance for Chinese numerals
        self.assertLess(self.cell3.compute_cer("1949年增长了20%。", "一九四九年增长了20%"), 0.05)
        self.assertGreater(self.cell3.compute_cer("制度演进推动经济增长", "无关内容"), 0.7)

    @unittest.skipIf(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, "ffmpeg/ffprobe required")
    def test_rolling_icl_pinning_qc_circuit_breaker_checkpoint_and_m4b_mux(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            drive_job_dir = td_path / "drive_job"
            local_job_dir = td_path / "local_job"
            cover_path = drive_job_dir / "cover.png"
            drive_job_dir.mkdir(parents=True)
            create_minimal_png(cover_path)

            # Build a 2-chapter plan where chapter 1 has a rolling chain of 3 chunks (chunk 2 triggers QC fail -> circuit breaker)
            plan = {
                "schema_version": 1,
                "preview_mode": False,
                "metadata": {"title": "制度与历史", "author": "测试作者", "cover_path": str(cover_path)},
                "voices": {"narrator": {"voice_name": "male"}, "secondary": {"voice_name": "female"}},
                "chapters": [
                    {
                        "chapter_idx": 1,
                        "chapter_id": "ch0001",
                        "title": "第一章 制度起点",
                        "char_count": 72,
                        "chunk_count": 3,
                        "chain_count": 1,
                        "chunks": [
                            {
                                "chunk_id": "ch0001_c00001",
                                "chapter_idx": 1,
                                "block_idx": 0,
                                "block_type": "body",
                                "voice_role": "narrator",
                                "text": "第一段正常文本用于验证主锚点生成以及向下一段传递滚动声学特征。",
                                "char_count": 31,
                                "language": "Chinese",
                                "chain_id": "ch0001_g0001",
                                "chain_pos": 0,
                                "pause_after_ms": 220,
                            },
                            {
                                "chunk_id": "ch0001_c00002",
                                "chapter_idx": 1,
                                "block_idx": 0,
                                "block_type": "body",
                                "voice_role": "narrator",
                                "text": "第二段含BAD_TAKE标记用于触发二级ASR复检与断链止损。",
                                "char_count": 30,
                                "language": "Auto",
                                "chain_id": "ch0001_g0001",
                                "chain_pos": 1,
                                "pause_after_ms": 220,
                            },
                            {
                                "chunk_id": "ch0001_c00003",
                                "chapter_idx": 1,
                                "block_idx": 0,
                                "block_type": "body",
                                "voice_role": "narrator",
                                "text": "第三段必须因为上一段兜底而重置回主锚点以防止误差传播。",
                                "char_count": 28,
                                "language": "Chinese",
                                "chain_id": "ch0001_g0001",
                                "chain_pos": 2,
                                "pause_after_ms": 600,
                            },
                        ],
                    },
                    {
                        "chapter_idx": 2,
                        "chapter_id": "ch0002",
                        "title": "第二章 长期演进",
                        "char_count": 30,
                        "chunk_count": 1,
                        "chain_count": 1,
                        "chunks": [
                            {
                                "chunk_id": "ch0002_c00001",
                                "chapter_idx": 2,
                                "block_idx": 0,
                                "block_type": "quote",
                                "voice_role": "secondary",
                                "text": "第二章引用块使用辅助音色进行平稳清晰的播讲测试。",
                                "char_count": 24,
                                "language": "Chinese",
                                "chain_id": "ch0002_g0001",
                                "chain_pos": 0,
                                "pause_after_ms": 600,
                            }
                        ],
                    },
                ],
            }

            fake_model = FakeQwen3Model(fail_hetero_batch=True, bad_chunk_ids={"BAD_TAKE"})
            master_narr = fake_model.create_voice_clone_prompt(ref_audio="narrator.wav", ref_text="主讲参考")[0]
            master_sec = fake_model.create_voice_clone_prompt(ref_audio="secondary.wav", ref_text="辅助参考")[0]
            fake_asr = FakeASRVerifier(bad_markers={"BAD_TAKE"})

            synth = self.cell3.RollingICLSynthesizer(
                fake_model,
                {"narrator": master_narr, "secondary": master_sec},
                asr_verifier=fake_asr,
                asr_mode="suspicious",
                asr_max_cer=0.28,
                pin_speaker=True,
                max_retries=3,
            )

            ch1_sum = self.cell3.process_chapter(
                plan["chapters"][0],
                synthesizer=synth,
                batch_size=2,
                local_job_dir=local_job_dir,
                drive_job_dir=drive_job_dir,
                preview_mode=False,
                force_rerun=False,
            )
            ch2_sum = self.cell3.process_chapter(
                plan["chapters"][1],
                synthesizer=synth,
                batch_size=2,
                local_job_dir=local_job_dir,
                drive_job_dir=drive_job_dir,
                preview_mode=False,
                force_rerun=False,
            )

            # Verify speaker embedding was pinned to narrator master (1.0, not drifted 9.9) on chunk 2 rolling prompt
            self.assertEqual(len(fake_model.rolling_created), 1)
            self.assertTrue(np.allclose(fake_model.rolling_created[0].ref_spk_embedding, master_narr.ref_spk_embedding))
            # Verify chunk 2 triggered ASR & retries & fallback; chunk 3 did NOT use rolling from bad chunk 2
            self.assertEqual(ch1_sum["retried_chunks"], 1)
            self.assertEqual(ch1_sum["fallback_chunks"], 1)
            self.assertGreaterEqual(len(fake_asr.checked_texts), 1)
            # Verify temporary checkpoint tar was cleaned up after chapter finished
            self.assertFalse((drive_job_dir / "checkpoints" / "ch0001.tar").exists())
            self.assertTrue(Path(ch1_sum["m4a_path"]).is_file())
            self.assertTrue(Path(ch2_sum["m4a_path"]).is_file())

            # Test Cell4 lossless .m4b muxing with embedded chapter markers & cover art
            out_m4b = drive_job_dir / "制度与历史.m4b"
            m4b_info = self.cell4.mux_chapters_to_m4b(
                [ch1_sum, ch2_sum],
                out_m4b=out_m4b,
                work_dir=local_job_dir / "_mux",
                title="制度与历史",
                author="测试作者",
                cover_path=cover_path,
            )
            self.assertTrue(m4b_info["valid"])
            self.assertEqual(m4b_info["chapter_count"], 2)
            self.assertTrue(out_m4b.is_file())

            # Verify via real ffprobe that chapter titles and attached cover pic are embedded
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_chapters", "-show_streams", "-of", "json", str(out_m4b)],
                capture_output=True,
                text=True,
                check=True,
            )
            pdata = json.loads(probe.stdout)
            chap_titles = [c["tags"]["title"] for c in pdata["chapters"]]
            self.assertEqual(chap_titles, ["第一章 制度起点", "第二章 长期演进"])
            attached = [s for s in pdata["streams"] if s.get("disposition", {}).get("attached_pic") == 1]
            self.assertEqual(len(attached), 1)

            report, md_text = self.cell4.build_qc_report_and_markdown(
                plan,
                [ch1_sum, ch2_sum],
                output_audio_path=out_m4b,
                output_info=m4b_info,
                missing_chapters=[],
                preview_mode=False,
            )
            self.assertEqual(report["packaged_chapters"], 2)
            self.assertEqual(report["fallback_chunks"], 1)
            self.assertIn("第一章 制度起点", md_text)
            self.assertIn("ch0001_c00002", md_text)

    def test_checkpoint_tar_sync_and_restore_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            local_a = td_path / "local_a"
            local_b = td_path / "local_b"
            drive_tar = td_path / "drive" / "ch0001.tar"
            wav = np.linspace(-0.2, 0.2, 24000, dtype=np.float32)
            self.cell3.save_chunk_audio(wav, 24000, local_a / "ch0001_c00001")
            (local_a / "chapter_qc.json").write_text(json.dumps({"ch0001_c00001": {"passed": True}}), encoding="utf-8")

            self.cell3.sync_chapter_checkpoint_to_drive(local_a, drive_tar)
            self.assertTrue(drive_tar.is_file())

            restored_qc = self.cell3.restore_chapter_checkpoint_from_drive(drive_tar, local_b)
            self.assertTrue(restored_qc["ch0001_c00001"]["passed"])
            loaded = self.cell3.load_chunk_audio(local_b, "ch0001_c00001")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded[1], 24000)
            self.assertEqual(len(loaded[0]), 24000)


class FakeLocalExecRunner:
    def __init__(self, *, dry_run: bool = False):
        self.dry_run = dry_run
        self.session = "qwen3tts"
        self.gpu = "L4"
        self.requested_gpu = "L4"
        self.session_active = True
        self.gpu_attempts: list[dict[str, Any]] = []
        self.exec_disconnect_retries: list[dict[str, Any]] = []

    def exec_code(self, code: str, *, stage: str = "EXEC", **kwargs):
        buf = io.StringIO()
        ns = {"__name__": "__main__"}
        with contextlib.redirect_stdout(buf):
            exec(compile(code, f"<remote:{stage}>", "exec"), ns, ns)
        return subprocess.CompletedProcess(["colab", "exec"], 0, buf.getvalue(), "")


class TestRunTtsCli(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cli = load_module("qwen3_tts_run_tts", TTS_DIR / "run_tts.py")

    def test_directory_auto_detection_chapter_dir_vs_batch_books(self):
        with tempfile.TemporaryDirectory() as td:
            drive_mount = td
            drive_root = str(Path(td) / "MyDrive")
            # 1) Chapter directory
            ch_dir = Path(drive_root) / "国富论_分章"
            ch_dir.mkdir(parents=True)
            (ch_dir / "01_导论.txt").write_text("导论正文", encoding="utf-8")
            (ch_dir / "02_第一章.txt").write_text("第一章正文", encoding="utf-8")
            (ch_dir / "03_第二章.txt").write_text("第二章正文", encoding="utf-8")

            # 2) Multi-book batch directory
            books_dir = Path(drive_root) / "书架"
            books_dir.mkdir(parents=True)
            (books_dir / "人类简史.epub").write_bytes(b"PK")
            (books_dir / "枪炮病菌与钢铁.md").write_text("# 第一章", encoding="utf-8")

            runner = FakeLocalExecRunner()
            logger = self.cli.RunLogger(Path(td), "qwen3tts", "test", enabled=False)

            res_ch = self.cli.resolve_and_verify_remote_inputs(
                runner, logger, ["国富论_分章/"], drive_mount=drive_mount, drive_root=drive_root
            )
            self.assertEqual(res_ch, [(str(ch_dir), True)])

            res_books = self.cli.resolve_and_verify_remote_inputs(
                runner, logger, ["书架/"], drive_mount=drive_mount, drive_root=drive_root
            )
            self.assertEqual(
                res_books,
                [(str(books_dir / "人类简史.epub"), False), (str(books_dir / "枪炮病菌与钢铁.md"), False)],
            )

            # Force override --batch-dir on chapter folder expands each txt as a separate job
            res_forced_batch = self.cli.resolve_and_verify_remote_inputs(
                runner, logger, ["国富论_分章/"], drive_mount=drive_mount, drive_root=drive_root, batch_dir=True
            )
            self.assertEqual(len(res_forced_batch), 3)
            self.assertTrue(all(not is_ch for _, is_ch in res_forced_batch))

    def test_dry_run_preview_and_cli_validation(self):
        with tempfile.TemporaryDirectory() as td:
            rc = self.cli.main(
                [
                    "books/人类简史.epub",
                    "--voice",
                    "male",
                    "--secondary-voice",
                    "female",
                    "--preview",
                    "--dry-run",
                    "--no-log",
                    "-o",
                    td,
                ]
            )
            self.assertEqual(rc, 0)

        # Mutually exclusive flags must fail arg parsing
        with self.assertRaises(SystemExit):
            self.cli.parse_args(["books/", "--as-chapter-dir", "--batch-dir"])


if __name__ == "__main__":
    unittest.main()
