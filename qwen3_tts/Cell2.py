"""Qwen3-TTS 有声书 Pipeline Step 2: 严格纯正文提取、语义切块/滚动链规划与双音色参考音频准备。

功能:
1. 支持单文件（.txt / .md / .epub）以及分章文件夹（目录内多个 .txt/.md），自动识别章节与元数据（含 EPUB 封面）。
2. 严格纯正文提取（面向中文非虚构/社科/历史/学术/技术书籍）：
   - 仅保留：标题（heading）、正文段落（body）、引用块（quote）
   - 静默丢弃：表格、代码块、LaTeX 公式、图片与图注、脚注/尾注及行内脚标、URL、页眉页脚、参考文献/索引/目录/版权页等非正文附录
   - 口语化规范：清理 Markdown 行内格式，规范年份/区间/百分号/温度/符号，保留英文术语；可选加载自定义 pronunciation.json
3. 语义切块与严格 Rolling ICL 链规划：
   - 目标块长 45–85 字（约 10–18 秒完整句群，恰好落入 Qwen3-TTS 最佳参考窗，无需脆弱的强制对齐切片）
   - 遇到换章、标题、引用块切换（双音色切换）或达到滚动窗口上限 ROLLING_WINDOW 时开启新滚动链（重置回主锚点）
   - 按块自动分配 language：含英文单词/缩写的块用 "Auto"，纯中文块用 "Chinese"（可强制覆盖）
   - 分配分级停顿（同段续接 / 换段 / 引用前后 / 小节标题 / 章节标题）
4. 双音色参考音频准备（Google Drive 音色库）:
   - 从 DRIVE_VOICES_DIR/<音色名>/ 加载主讲（VOICE_NAME）与可选辅助音色（SECONDARY_VOICE_NAME，用于标题和引用块）
   - 使用 ffmpeg 自动重采样为 24kHz 单声道、去除首尾死静音并做响度标准化
   - 若目录内没有手写 ref.txt，自动用本地 faster-whisper (CPU int8) 转写一次并缓存 ref.auto.txt 回云盘音色目录

环境变量配置:
    INPUT_PATH            : 待制作书籍文件或分章目录路径
    JOB_DIR               : Google Drive 任务目录（存放 book_plan.json、voices/、chapters/、preview/ 等）
    DRIVE_VOICES_DIR      : 云盘音色库根目录（默认 /content/drive/MyDrive/qwen3_tts_voices）
    VOICE_NAME            : 主讲音色名称（默认 default）
    SECONDARY_VOICE_NAME  : 辅助音色名称（标题/引用块使用；留空则回退主讲音色）
    CHUNK_MIN_CHARS       : 最小合并字数（默认 32）
    CHUNK_TARGET_CHARS    : 目标切块字数（默认 68）
    CHUNK_MAX_CHARS       : 单块最大字数（默认 95）
    ROLLING_WINDOW        : 单条 Rolling ICL 链最大步数（默认 4）
    FORCE_LANGUAGE        : auto | Chinese | English（默认 auto：含英文术语用 Auto，纯中文用 Chinese）
    PREVIEW_MODE          : 1=仅截取前约 2 分钟涵盖标题+正文+引用的试听计划（默认 0）
    PREVIEW_MAX_CHARS     : 试听模式目标最大字数（默认 520）
    CHAPTER_SELECTION     : 可选章节范围（如 "1-3,5"；留空表示全书）
    BOOK_TITLE            : 可选手动覆盖书名
    BOOK_AUTHOR           : 可选手动覆盖作者
    PRONUNCIATION_DICT    : 可选自定义替换词典 JSON 路径
    ASR_MODEL_SIZE        : 自动转写缺失 ref.txt 用的 Whisper 模型（默认 small）
    ASR_DEVICE            : cpu | cuda（默认 cpu）
    ASR_COMPUTE_TYPE      : int8 | float16（默认 int8）
    HF_CACHE_DIR          : HuggingFace 本地缓存目录（默认 /content/hf_cache）
    HF_TOKEN              : 可选 HuggingFace 访问令牌（CLI 模式由本地 .env 安全透传）
    HF_SKIP_COLAB_SECRETS : 1=跳过 Colab Secrets 查询（非 UI 模式避免 10s 超时）；auto=默认按环境自动判断
    FORCE_REPLAN          : 1=强制重新解析文本与规划（默认 0）
"""

from __future__ import annotations

import html
import importlib
import json
import os
import posixpath
import re
import shutil
import subprocess
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

# 在导入 faster_whisper / huggingface_hub 之前配置缓存目录与高速下载
HF_CACHE_DIR = os.environ.get("HF_CACHE_DIR", "/content/hf_cache")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_HOME", HF_CACHE_DIR)
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

INPUT_PATH = os.environ.get("INPUT_PATH", "")
JOB_DIR = Path(os.environ.get("JOB_DIR", "/content/drive/MyDrive/qwen3_tts_jobs/default_book"))
DRIVE_VOICES_DIR = Path(os.environ.get("DRIVE_VOICES_DIR", "/content/drive/MyDrive/qwen3_tts_voices"))
VOICE_NAME = os.environ.get("VOICE_NAME", "default").strip() or "default"
SECONDARY_VOICE_NAME = os.environ.get("SECONDARY_VOICE_NAME", "").strip()

CHUNK_MIN_CHARS = int(os.environ.get("CHUNK_MIN_CHARS", "32"))
CHUNK_TARGET_CHARS = int(os.environ.get("CHUNK_TARGET_CHARS", "68"))
CHUNK_MAX_CHARS = int(os.environ.get("CHUNK_MAX_CHARS", "95"))
ROLLING_WINDOW = max(1, int(os.environ.get("ROLLING_WINDOW", "4")))
FORCE_LANGUAGE = os.environ.get("FORCE_LANGUAGE", "auto").strip()
PREVIEW_MODE = os.environ.get("PREVIEW_MODE", "0").strip().lower() in ("1", "true", "yes")
PREVIEW_MAX_CHARS = int(os.environ.get("PREVIEW_MAX_CHARS", "520"))
CHAPTER_SELECTION = os.environ.get("CHAPTER_SELECTION", "").strip()
BOOK_TITLE_OVERRIDE = os.environ.get("BOOK_TITLE", "").strip()
BOOK_AUTHOR_OVERRIDE = os.environ.get("BOOK_AUTHOR", "").strip()
PRONUNCIATION_DICT_PATH = os.environ.get("PRONUNCIATION_DICT", "").strip()

ASR_MODEL_SIZE = os.environ.get("ASR_MODEL_SIZE", "small").strip()
ASR_DEVICE = os.environ.get("ASR_DEVICE", "cpu").strip()
ASR_COMPUTE_TYPE = os.environ.get("ASR_COMPUTE_TYPE", "int8").strip()
FORCE_REPLAN = os.environ.get("FORCE_REPLAN", "0").strip().lower() in ("1", "true", "yes")

AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac")
TEXT_EXTS = (".txt", ".md", ".markdown")
PSEUDO_CHAPTER_TARGET_CHARS = 18000

# 纯非正文附录/导航章节标题过滤（保留序言/前言/引言/导论/后记/跋等可读正文）
SKIP_CHAPTER_TITLE_RE = re.compile(
    r"^(?:"
    r"目录|总目录|目\s*录|简目|细目|插图目录|图表目录|表格目录|图目|表目|"
    r"版权|版权页|版权信息|图书在版编目|CIP\s*数据|出版说明|"
    r"参考文献|主要参考文献|参考书目|引用文献|延伸阅读书目|文献索引|征引书目|"
    r"索引|人名索引|主题索引|名词索引|术语索引|术语表|缩略语表|大事年表|"
    r"注释|尾注|脚注|全书注释|译名对照表|中外人名对照表|"
    r"table\s+of\s+contents|contents|copyright|colophon|bibliography|"
    r"references|works\s+cited|further\s+reading|index|list\s+of\s+(?:figures|tables)|"
    r"endnotes|footnotes|notes|glossary|abbreviations"
    r")(?:\s*[:：\-—].*)?$",
    re.IGNORECASE,
)

# 章节标题正则（用于纯文本 .txt 分章）
TXT_CHAPTER_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:第\s*[零一二三四五六七八九十百千万两〇\d]+\s*[章卷篇部回辑](?:\s+.*|[:：].*)?)|"
    r"(?:(?:序言|自序|他序|译序|再版序|序|前言|引言|导言|导论|绪论|引论|总论|结语|尾声|后记|译后记|跋|代序|代后记)(?:\s+.*|[:：].*)?)|"
    r"(?:(?:Chapter|Part|Section|Book)\s+[\dIVXLC]+(?:\b.*)?)|"
    r"(?:(?:Prologue|Introduction|Preface|Foreword|Conclusion|Epilogue|Afterword)(?:\s+.*|[:：].*)?)"
    r")$",
    re.IGNORECASE,
)

# 图注/表注/来源说明/页码/分隔线等噪声行正则
CAPTION_OR_META_LINE_RE = re.compile(
    r"^(?:"
    r"(?:图|表|附图|附表|插图|图表|图版|示意图|框图)\s*[\d一二三四五六七八九十]+(?:[-.\s]\d+)*(?:[\s:：.\u3000].*|$)|"
    r"(?:Fig(?:ure)?\.?|Table|Chart|Plate|Map|Box)\s*\d+(?:[-.]\d+)*(?:[\s:.].*|$)|"
    r"(?:注|注释|资料来源|数据来源|图片来源|图源|表源|来源|说明)\s*\d*\s*[:：].*|"
    r"(?:Source|Note|Notes)\s*[:：].*|"
    r"[-—–_=*~·•]{3,}\s*$|"
    r"(?:第\s*\d+\s*页|p{1,2}\.\s*\d+(?:\s*[-–]\s*\d+)?|[-—–]\s*\d+\s*[-—–]|\d{1,5})\s*$|"
    r"(?:https?://\S+|www\.\S+)\s*$"
    r")$",
    re.IGNORECASE,
)

# 脚注定义行（如 `[^1]: ...`、`[1] ...`、`① ...`、`1. Author, Title (2020)`）
FOOTNOTE_DEF_LINE_RE = re.compile(
    r"^(?:"
    r"\[\^[^\]]+\]\s*[:：].*|"
    r"\[\d{1,4}\]\s+.+|"
    r"[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]\s*.+|"
    r"[†‡§¶∗*]{1,3}\s+.+"
    r")$"
)

# 强中文字符与英文词检测
CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
ENGLISH_WORD_RE = re.compile(r"[A-Za-z]{2,}")
SENTENCE_END_CHARS = set("。！？!?;；")
CLAUSE_BREAK_CHARS = set("，,、：:—…")
CLOSING_QUOTES = set("”’」』》）】)]\"'")
OPENING_QUOTES = set("“‘「『《（【([\"")


@dataclass
class ProseBlock:
    block_type: str  # "heading" | "body" | "quote"
    text: str
    heading_level: int = 0  # 1=章标题, 2+=节标题, 0=非标题


@dataclass
class RawChapter:
    title: str
    blocks: list[ProseBlock]


def natural_sort_key(name: str) -> tuple[list[int | str], str]:
    parts = [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", name)]
    return parts, name


def parse_chapter_selection(spec: str, total_chapters: int) -> set[int]:
    """解析章节选择表达式（1-indexed），如 '1-3,5,8-10' -> {1,2,3,5,8,9,10}。"""
    if not spec.strip():
        return set(range(1, total_chapters + 1))
    selected: set[int] = set()
    for part in re.split(r"[,，\s]+", spec.strip()):
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo = int(lo_s.strip()) if lo_s.strip() else 1
            hi = int(hi_s.strip()) if hi_s.strip() else total_chapters
            if lo > hi:
                lo, hi = hi, lo
            for idx in range(max(1, lo), min(total_chapters, hi) + 1):
                selected.add(idx)
        else:
            idx = int(part)
            if 1 <= idx <= total_chapters:
                selected.add(idx)
    return selected


def is_skip_chapter_title(title: str) -> bool:
    cleaned = re.sub(r"\s+", " ", title.strip())
    if not cleaned:
        return False
    return bool(SKIP_CHAPTER_TITLE_RE.match(cleaned))


def looks_like_bibliography_paragraph(text: str) -> bool:
    """识别孤立的学术参考文献条目（如 `[1] 张三. 某某书[M]. 北京: 商务印书馆, 2018.`）。"""
    s = text.strip()
    if not s:
        return True
    if re.search(r"\[(?:M|J|D|C|R|N|EB/OL|DB/OL|S|P)\]", s):
        return True
    if re.match(r"^(?:\[\d+\]|\d+\.)\s+[A-Z][a-z]+,\s+[A-Z]\.", s):
        return True
    if re.search(r"\b(?:ISBN|ISSN|DOI)\s*[:：]?\s*[\dX\-./]+", s, re.IGNORECASE):
        return True
    return False


def load_pronunciation_dict(input_path: Path, job_dir: Path) -> dict[str, str]:
    """加载可选的自定义替换词典（按显式路径 > 书籍同目录 > 任务目录优先级查找）。"""
    candidates: list[Path] = []
    if PRONUNCIATION_DICT_PATH:
        candidates.append(Path(PRONUNCIATION_DICT_PATH))
    if input_path.is_file():
        candidates.append(input_path.parent / "pronunciation.json")
    elif input_path.is_dir():
        candidates.append(input_path / "pronunciation.json")
    candidates.append(job_dir / "pronunciation.json")

    for cand in candidates:
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    mapping = {str(k): str(v) for k, v in data.items() if str(k).strip()}
                    print(f"📖 [Cell2] 已加载自定义读音替换词典: {cand} ({len(mapping)} 条)", flush=True)
                    return mapping
            except Exception as exc:
                print(f"⚠️ [Cell2] 读取替换词典失败 ({cand})，将忽略: {exc}", flush=True)
    return {}


def clean_inline_markdown_and_noise(text: str) -> str:
    """清理行内 Markdown、LaTeX 公式、脚标、URL 及学术图表指引等非正文杂项。"""
    s = html.unescape(text)
    # 删除 HTML 注释与标签
    s = re.sub(r"<!--.*?-->", "", s, flags=re.DOTALL)
    s = re.sub(r"<sup\b[^>]*>.*?</sup>", "", s, flags=re.IGNORECASE | re.DOTALL)
    s = re.sub(r"<[^>]+>", "", s)
    # 删除块级与行内 LaTeX 公式
    s = re.sub(r"\$\$.*?\$\$", " ", s, flags=re.DOTALL)
    s = re.sub(r"\\\[.*?\\\]", " ", s, flags=re.DOTALL)
    s = re.sub(r"\\\(.*?\\\)", " ", s, flags=re.DOTALL)
    # 避免误删 `$100` 货币：仅清理成对且含公式特征或非纯货币数字的 `$...$`
    s = re.sub(r"\$(?!\s*\d+(?:[.,]\d+)?\s*(?:美元|美金|万|亿|M|B|K)?\b)[^$\n]{1,120}\$", " ", s)
    # 删除 Markdown 图片 ![alt](url)
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)
    s = re.sub(r"!\[[^\]]*\]\[[^\]]*\]", "", s)
    # Markdown 链接 [text](url) -> text（若锚文本本身是 URL 则丢弃）
    def _replace_md_link(m: re.Match[str]) -> str:
        anchor = m.group(1).strip()
        if re.match(r"^(?:https?://|www\.)", anchor, re.IGNORECASE):
            return ""
        return anchor

    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", _replace_md_link, s)
    # 行内代码：保留短术语（英文/数字词），复杂代码表达式静默丢弃
    def _replace_inline_code(m: re.Match[str]) -> str:
        inner = m.group(1).strip()
        if re.fullmatch(r"[A-Za-z0-9_.\-+/]{1,28}", inner) and not re.search(r"[(){}\[\];=<>]", inner):
            return inner
        return " "

    s = re.sub(r"`([^`\n]+)`", _replace_inline_code, s)
    # 去掉加粗/斜体/删除线标记
    s = re.sub(r"(\*\*|__)(.+?)\1", r"\2", s)
    s = re.sub(r"(?<!\w)(\*|_)(?!\s)(.+?)(?<!\s)\1(?!\w)", r"\2", s)
    s = re.sub(r"~~(.+?)~~", r"\1", s)
    # 删除行内脚注标记：`[^1]`、`[1]`、`[1,2]`、`[1-3]`、`[注1]`、`①`~`⑳`、上标数字
    s = re.sub(r"\[\^[^\]]+\]", "", s)
    s = re.sub(r"\[(?:注\s*)?\d{1,4}(?:\s*[,，\-–~]\s*\d{1,4})*\]", "", s)
    s = re.sub(r"[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]", "", s)
    s = re.sub(r"[¹²³⁴⁵⁶⁷⁸⁹⁰]+", "", s)
    # 删除纯引用/图表括号指引（如 `（见图3-1）`、`（表2）`、`（详见注12）`、`(Fig. 2)`）
    s = re.sub(
        r"[（(]\s*(?:详?见|参?见|如)?\s*(?:图|表|附图|附表|插图|注|脚注|附录|Fig\.?|Figure|Table|Appendix|see\s+Fig\.?)\s*[\d一二三四五六七八九十A-Za-z\-.\s]*?(?:所示)?\s*[）)]",
        "",
        s,
        flags=re.IGNORECASE,
    )
    # 删除裸 URL 与 email
    s = re.sub(r"(?:https?://|ftp://|www\.)\S+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "", s)
    # 删除因剥离内容遗留的空括号与孤立标记
    s = re.sub(r"[（(]\s*[,，;；、.\-–—]*\s*[）)]", "", s)
    s = re.sub(r"\[\s*\]", "", s)
    # 规范空白
    s = s.replace("\u00a0", " ").replace("\u3000", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_spoken_chinese(
    text: str,
    custom_dict: dict[str, str] | None = None,
    *,
    is_heading: bool = False,
) -> str:
    """面向中文非虚构有声书的基础口语化规范（重点修复年份区间/单位/符号，避免破坏英文术语）。"""
    s = text.strip()
    if not s:
        return ""

    if custom_dict:
        # 按键长降序替换，防止短词提前截断长专有名词
        for src in sorted(custom_dict.keys(), key=len, reverse=True):
            s = s.replace(src, custom_dict[src])

    # 统一省略号与破折号
    s = re.sub(r"\.{3,}|。{2,}|…{2,}", "……", s)
    s = re.sub(r"——+|—{2,}|-{2,}", "——", s)
    # 年份区间：`1949-1976年` / `1949–1976` -> `1949至1976年`
    s = re.sub(r"(?<!\d)((?:1\d{3}|20\d{2}))\s*[-–—~～]\s*((?:1\d{3}|20\d{2}))(\s*年)?", r"\1至\2\3", s)
    # 百分数与数值区间：`20%-30%` -> `20%到30%`，`3~5倍` -> `3到5倍`
    s = re.sub(r"(\d+(?:\.\d+)?%)\s*[-–—~～]\s*(\d+(?:\.\d+)?%)", r"\1到\2", s)
    s = re.sub(r"(?<!\d)(\d+(?:\.\d+)?)\s*[~～–]\s*(\d+(?:\.\d+)?)", r"\1到\2", s)
    # 常见物理/数学/统计符号口语化
    s = re.sub(r"(?:℃|°C)", "摄氏度", s)
    s = re.sub(r"(?:℉|°F)", "华氏度", s)
    s = s.replace("‰", "千分之")
    s = s.replace("±", "正负")
    s = s.replace("≈", "约等于")
    s = s.replace("≥", "大于等于")
    s = s.replace("≤", "小于等于")
    s = s.replace("≠", "不等于")
    s = re.sub(r"(\d)\s*[×xX]\s*(\d)", r"\1乘以\2", s)
    # 去掉正文中文字符之间多余的 OCR 断字空格；标题保留“第一章 标题”语义空格以利于书签与停顿
    if not is_heading:
        s = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[，。！？；：、）】》”’])", "", s)
    s = re.sub(r"(?<=[（【《“‘])\s+(?=[\u4e00-\u9fff])", "", s)
    # 清理多余连续标点
    s = re.sub(r"([，。！？；：、])\1+", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    # 若残余内容完全不含任何中英文或数字，视为无效片段丢弃
    if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", s):
        return ""
    return s


def read_text_with_encoding_fallback(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk", "utf-16"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def is_markdown_table_separator(line: str) -> bool:
    stripped = line.strip()
    if "|" not in stripped:
        return False
    cells = [c.strip() for c in stripped.strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c) for c in cells)


def is_markdown_table_row(line: str) -> bool:
    stripped = line.strip()
    return stripped.count("|") >= 2 or (stripped.startswith("|") and stripped.endswith("|"))


def parse_markdown_to_chapters(
    md_text: str,
    default_title: str,
    custom_dict: dict[str, str] | None = None,
) -> list[RawChapter]:
    """严格提取 Markdown 中的标题、正文段落和引用块，静默丢弃图表/公式/代码/脚注/附录。"""
    # 先移除多行 HTML 非正文容器与代码块/公式块
    text = md_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"<!--.*?-->", "\n", text, flags=re.DOTALL)
    text = re.sub(
        r"<(table|figure|figcaption|pre|code|script|style|math|svg|aside|nav)\b[^>]*>.*?</\1>",
        "\n",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(r"\$\$.*?\$\$", "\n", text, flags=re.DOTALL)
    text = re.sub(r"\\\[.*?\\\]", "\n", text, flags=re.DOTALL)

    lines = text.split("\n")
    in_fence = False
    fence_char = ""
    raw_items: list[tuple[str, int, str]] = []  # (kind, level, raw_text)
    para_buf: list[str] = []
    quote_buf: list[str] = []

    def _flush_para() -> None:
        if para_buf:
            joined = " ".join(para_buf).strip()
            para_buf.clear()
            if joined:
                raw_items.append(("body", 0, joined))

    def _flush_quote() -> None:
        if quote_buf:
            joined = " ".join(quote_buf).strip()
            quote_buf.clear()
            if joined:
                raw_items.append(("quote", 0, joined))

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        # 围栏代码块 ``` 或 ~~~
        fence_m = re.match(r"^(`{3,}|~{3,})", stripped)
        if fence_m:
            _flush_para()
            _flush_quote()
            if not in_fence:
                in_fence = True
                fence_char = fence_m.group(1)[0]
            elif stripped.startswith(fence_char * 3):
                in_fence = False
                fence_char = ""
            i += 1
            continue
        if in_fence:
            i += 1
            continue

        if not stripped:
            _flush_para()
            _flush_quote()
            i += 1
            continue

        # 跳过纯分隔线、纯图片行、图注/表注、脚注定义行
        if (
            re.fullmatch(r"[-*_]{3,}", stripped)
            or re.fullmatch(r"!\[[^\]]*\]\([^)]*\)", stripped)
            or CAPTION_OR_META_LINE_RE.match(stripped)
            or FOOTNOTE_DEF_LINE_RE.match(stripped)
        ):
            _flush_para()
            _flush_quote()
            i += 1
            continue

        # 跳过 Markdown 表格块
        if is_markdown_table_row(stripped) and (
            (i + 1 < n and is_markdown_table_separator(lines[i + 1])) or is_markdown_table_separator(stripped)
        ):
            _flush_para()
            _flush_quote()
            while i < n and lines[i].strip() and (
                is_markdown_table_row(lines[i]) or is_markdown_table_separator(lines[i])
            ):
                i += 1
            continue

        # Markdown 标题
        heading_m = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", stripped)
        if heading_m:
            _flush_para()
            _flush_quote()
            level = len(heading_m.group(1))
            raw_items.append(("heading", level, heading_m.group(2).strip()))
            i += 1
            continue

        # 引用块 >
        if stripped.startswith(">"):
            _flush_para()
            q_content = re.sub(r"^>+\s*", "", stripped).strip()
            if q_content and not CAPTION_OR_META_LINE_RE.match(q_content):
                quote_buf.append(q_content)
            i += 1
            continue

        # 无序/有序列表项按自然段落朗读（剥离列表符号，避免丢掉非虚构要点）
        list_m = re.match(r"^(?:[-*+•▪]\s+|\d+[.)、]\s+)(.+)$", stripped)
        if list_m:
            _flush_para()
            _flush_quote()
            item_text = list_m.group(1).strip()
            if item_text and not CAPTION_OR_META_LINE_RE.match(item_text):
                raw_items.append(("body", 0, item_text))
            i += 1
            continue

        _flush_quote()
        para_buf.append(stripped)
        i += 1

    _flush_para()
    _flush_quote()

    # 决定分章所用的标题级别（优先 H1；若只有一个书名 H1 且存在多个 H2，则按 H2 分章）
    h1_count = sum(1 for k, lv, _ in raw_items if k == "heading" and lv == 1)
    h2_count = sum(1 for k, lv, _ in raw_items if k == "heading" and lv == 2)
    chapter_level = 2 if (h1_count <= 1 and h2_count >= 2) else 1

    chapters: list[RawChapter] = []
    current_title = default_title
    current_blocks: list[ProseBlock] = []
    skipping_appendix = False

    def _commit_chapter() -> None:
        nonlocal current_blocks
        # 过滤只有标题没有正文的空章，以及明确的非正文附录章
        has_content = any(b.block_type in ("body", "quote") for b in current_blocks)
        if has_content and not is_skip_chapter_title(current_title):
            chapters.append(RawChapter(title=current_title, blocks=current_blocks))
        current_blocks = []

    for kind, level, raw_text in raw_items:
        cleaned = normalize_spoken_chinese(
            clean_inline_markdown_and_noise(raw_text),
            custom_dict,
            is_heading=(kind == "heading"),
        )
        if not cleaned:
            continue

        if kind == "heading":
            # 如果整书只有 1 个顶级 H1 书名且在最开头，用它作书名并继续等待章节
            if level == 1 and chapter_level == 2 and not chapters and not current_blocks:
                current_title = cleaned
                continue

            if level <= chapter_level or (level == 2 and TXT_CHAPTER_HEADING_RE.match(cleaned)):
                _commit_chapter()
                current_title = cleaned
                skipping_appendix = is_skip_chapter_title(cleaned)
                if not skipping_appendix:
                    current_blocks = [ProseBlock(block_type="heading", text=cleaned, heading_level=1)]
            else:
                if not skipping_appendix and not is_skip_chapter_title(cleaned):
                    current_blocks.append(ProseBlock(block_type="heading", text=cleaned, heading_level=2))
            continue

        if skipping_appendix:
            continue

        if kind == "body" and looks_like_bibliography_paragraph(cleaned):
            continue

        current_blocks.append(ProseBlock(block_type=kind, text=cleaned, heading_level=0))

    _commit_chapter()

    if not chapters:
        return []
    return _ensure_reasonable_chapter_sizes(chapters)


def parse_txt_to_chapters(
    txt_text: str,
    default_title: str,
    custom_dict: dict[str, str] | None = None,
) -> list[RawChapter]:
    """解析纯文本 .txt 为章节与严格纯正文块（自动识别中英文章节标题，无标题时均衡切分）。"""
    text = txt_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\$\$.*?\$\$", "\n", text, flags=re.DOTALL)
    text = re.sub(r"\\\[.*?\\\]", "\n", text, flags=re.DOTALL)

    lines = text.split("\n")
    chapters: list[RawChapter] = []
    current_title = default_title
    current_blocks: list[ProseBlock] = []
    skipping_appendix = False
    para_buf: list[str] = []
    quote_buf: list[str] = []

    def _flush_para() -> None:
        if not para_buf:
            return
        raw_p = "".join(para_buf) if _lines_look_hard_wrapped_cjk(para_buf) else " ".join(para_buf)
        para_buf.clear()
        if skipping_appendix:
            return
        cleaned = normalize_spoken_chinese(clean_inline_markdown_and_noise(raw_p), custom_dict)
        if cleaned and not looks_like_bibliography_paragraph(cleaned):
            current_blocks.append(ProseBlock(block_type="body", text=cleaned, heading_level=0))

    def _flush_quote() -> None:
        if not quote_buf:
            return
        raw_q = " ".join(quote_buf)
        quote_buf.clear()
        if skipping_appendix:
            return
        cleaned = normalize_spoken_chinese(clean_inline_markdown_and_noise(raw_q), custom_dict)
        if cleaned:
            current_blocks.append(ProseBlock(block_type="quote", text=cleaned, heading_level=0))

    def _commit_chapter() -> None:
        nonlocal current_blocks
        has_content = any(b.block_type in ("body", "quote") for b in current_blocks)
        if has_content and not is_skip_chapter_title(current_title):
            chapters.append(RawChapter(title=current_title, blocks=current_blocks))
        current_blocks = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            _flush_para()
            _flush_quote()
            continue

        if CAPTION_OR_META_LINE_RE.match(stripped) or FOOTNOTE_DEF_LINE_RE.match(stripped):
            _flush_para()
            _flush_quote()
            continue

        # 显式引用块行（`>` 或全角缩进引文块）
        if stripped.startswith(">"):
            _flush_para()
            q_text = re.sub(r"^>+\s*", "", stripped).strip()
            if q_text:
                quote_buf.append(q_text)
            continue

        # 识别章标题（长度适中、不以句号结尾）
        if (
            len(stripped) <= 60
            and not stripped.endswith(("。", "，", "；", ",", ";"))
            and (TXT_CHAPTER_HEADING_RE.match(stripped) or is_skip_chapter_title(stripped))
        ):
            _flush_para()
            _flush_quote()
            cleaned_heading = normalize_spoken_chinese(
                clean_inline_markdown_and_noise(stripped),
                custom_dict,
                is_heading=True,
            )
            if cleaned_heading:
                _commit_chapter()
                current_title = cleaned_heading
                skipping_appendix = is_skip_chapter_title(cleaned_heading)
                if not skipping_appendix:
                    current_blocks = [ProseBlock(block_type="heading", text=cleaned_heading, heading_level=1)]
                continue

        _flush_quote()
        # 若上一行已以句末标点结尾且当前行带段首缩进（全角空格或 2+ 空格），视为新自然段
        if para_buf and (line.startswith(("\u3000", "  ", "\t")) or para_buf[-1][-1] in SENTENCE_END_CHARS | CLOSING_QUOTES):
            if line.startswith(("\u3000", "  ", "\t")):
                _flush_para()
        para_buf.append(stripped)

    _flush_para()
    _flush_quote()
    _commit_chapter()
    return _ensure_reasonable_chapter_sizes(chapters)


def _lines_look_hard_wrapped_cjk(lines: list[str]) -> bool:
    if len(lines) <= 1:
        return False
    cjk_edges = sum(
        1
        for a, b in zip(lines, lines[1:])
        if a and b and CJK_CHAR_RE.search(a[-1]) and CJK_CHAR_RE.search(b[0])
    )
    return cjk_edges >= len(lines) // 2


def _ensure_reasonable_chapter_sizes(chapters: list[RawChapter]) -> list[RawChapter]:
    """若整本超长文本完全无章标题（仅 1 章且超 35000 字），按段落均衡切分为伪章节方便续传与 M4B 跳转。"""
    if len(chapters) != 1:
        return chapters
    only = chapters[0]
    total_chars = sum(len(b.text) for b in only.blocks)
    if total_chars <= PSEUDO_CHAPTER_TARGET_CHARS * 2:
        return chapters

    split_chapters: list[RawChapter] = []
    cur_blocks: list[ProseBlock] = []
    cur_chars = 0
    part_idx = 1
    for block in only.blocks:
        if cur_blocks and cur_chars >= PSEUDO_CHAPTER_TARGET_CHARS and block.block_type != "heading":
            title = f"第{part_idx}部分"
            split_chapters.append(
                RawChapter(
                    title=title,
                    blocks=[ProseBlock(block_type="heading", text=title, heading_level=1), *cur_blocks],
                )
            )
            part_idx += 1
            cur_blocks = []
            cur_chars = 0
        cur_blocks.append(block)
        cur_chars += len(block.text)
    if cur_blocks:
        title = f"第{part_idx}部分"
        split_chapters.append(
            RawChapter(
                title=title,
                blocks=[ProseBlock(block_type="heading", text=title, heading_level=1), *cur_blocks],
            )
        )
    return split_chapters


class _StrictProseHTMLParser(HTMLParser):
    """纯标准库 XHTML/HTML 解析器：严格仅提取标题、正文段落和引用块，跳过非正文标签。"""

    SKIP_TAGS = {
        "script", "style", "table", "figure", "figcaption", "pre", "code",
        "math", "svg", "aside", "nav", "sup", "header", "footer", "noscript",
    }
    SKIP_CLASS_RE = re.compile(
        r"(?:footnote|endnote|noteref|caption|figcaption|table|bibliography|reference|pagebreak|pagenum|toc|sidebar|box|formula|equation)",
        re.IGNORECASE,
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[str, int, str]] = []
        self._skip_depth = 0
        self._quote_depth = 0
        self._cur_kind: str | None = None
        self._cur_level: int = 0
        self._buf: list[str] = []

    def _flush(self) -> None:
        if self._cur_kind and self._buf:
            text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            if text:
                self.blocks.append((self._cur_kind, self._cur_level, text))
        self._buf = []
        self._cur_kind = None
        self._cur_level = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls_and_type = f"{attr_map.get('class', '')} {attr_map.get('id', '')} {attr_map.get('epub:type', '')} {attr_map.get('role', '')}"

        if self._skip_depth > 0:
            self._skip_depth += 1
            return

        if tag in self.SKIP_TAGS or self.SKIP_CLASS_RE.search(cls_and_type):
            self._skip_depth = 1
            return

        if tag == "blockquote":
            self._flush()
            self._quote_depth += 1
            return

        if tag in ("h1", "h2", "h3", "h4"):
            self._flush()
            self._cur_kind = "heading"
            self._cur_level = int(tag[1])
            return

        if tag in ("p", "li"):
            self._flush()
            self._cur_kind = "quote" if self._quote_depth > 0 else "body"
            self._cur_level = 0
            return

        if tag == "br" and self._cur_kind is not None:
            self._buf.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._skip_depth > 0:
            self._skip_depth -= 1
            return

        if tag == "blockquote":
            self._flush()
            self._quote_depth = max(0, self._quote_depth - 1)
            return

        if tag in ("h1", "h2", "h3", "h4", "p", "li"):
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._cur_kind is not None:
            self._buf.append(data)
        elif self._quote_depth > 0 and data.strip():
            self._cur_kind = "quote"
            self._cur_level = 0
            self._buf.append(data)


def parse_epub_to_chapters(
    epub_path: Path,
    cover_out_dir: Path,
    custom_dict: dict[str, str] | None = None,
) -> tuple[list[RawChapter], dict[str, Any]]:
    """解析 EPUB（纯标准库 zipfile + OPF/NCX/HTML，零外部强依赖，同时兼容任意 EPUB 2/3）。"""
    meta: dict[str, Any] = {
        "title": epub_path.stem,
        "author": "",
        "cover_path": None,
    }
    chapters: list[RawChapter] = []

    with zipfile.ZipFile(epub_path, "r") as zf:
        names = set(zf.namelist())
        opf_path = ""
        if "META-INF/container.xml" in names:
            c_root = ET.fromstring(zf.read("META-INF/container.xml"))
            for elem in c_root.iter():
                if elem.tag.endswith("rootfile") and elem.attrib.get("full-path"):
                    opf_path = elem.attrib["full-path"]
                    break
        if not opf_path:
            opf_candidates = [n for n in names if n.lower().endswith(".opf")]
            if not opf_candidates:
                raise RuntimeError(f"❌ EPUB 中未找到 OPF 清单文件: {epub_path}")
            opf_path = opf_candidates[0]

        opf_dir = posixpath.dirname(opf_path)
        opf_root = ET.fromstring(zf.read(opf_path))

        # 读取元数据与封面 ID
        cover_item_id = ""
        for elem in opf_root.iter():
            local = elem.tag.split("}")[-1].lower()
            if local == "title" and (elem.text or "").strip() and meta["title"] == epub_path.stem:
                meta["title"] = (elem.text or "").strip()
            elif local == "creator" and (elem.text or "").strip() and not meta["author"]:
                meta["author"] = (elem.text or "").strip()
            elif local == "meta" and elem.attrib.get("name", "").lower() == "cover":
                cover_item_id = elem.attrib.get("content", "")

        manifest: dict[str, tuple[str, str, str]] = {}  # id -> (href, media_type, properties)
        for elem in opf_root.iter():
            if elem.tag.split("}")[-1].lower() == "item":
                item_id = elem.attrib.get("id", "")
                href = urllib.parse.unquote(elem.attrib.get("href", ""))
                media_type = elem.attrib.get("media-type", "")
                props = elem.attrib.get("properties", "")
                if item_id and href:
                    full_href = posixpath.normpath(posixpath.join(opf_dir, href)) if opf_dir else href
                    manifest[item_id] = (full_href, media_type, props)
                    if "cover-image" in props.split() and not cover_item_id:
                        cover_item_id = item_id

        # 导出封面图
        if cover_item_id and cover_item_id in manifest:
            cover_href, cover_mime, _ = manifest[cover_item_id]
            if cover_href in names:
                ext = ".png" if "png" in cover_mime.lower() or cover_href.lower().endswith(".png") else ".jpg"
                cover_out_dir.mkdir(parents=True, exist_ok=True)
                cover_dst = cover_out_dir / f"cover{ext}"
                cover_dst.write_bytes(zf.read(cover_href))
                meta["cover_path"] = str(cover_dst)

        # 读取 NCX 目录标题映射（href -> title）
        toc_titles: dict[str, str] = {}
        for item_id, (href, media_type, _) in manifest.items():
            if media_type == "application/x-dtbncx+xml" or href.lower().endswith(".ncx"):
                if href in names:
                    try:
                        ncx_root = ET.fromstring(zf.read(href))
                        ncx_dir = posixpath.dirname(href)
                        for np in ncx_root.iter():
                            if np.tag.split("}")[-1].lower() == "navpoint":
                                label = ""
                                src = ""
                                for sub in np.iter():
                                    sl = sub.tag.split("}")[-1].lower()
                                    if sl == "text" and (sub.text or "").strip() and not label:
                                        label = (sub.text or "").strip()
                                    elif sl == "content" and sub.attrib.get("src") and not src:
                                        src = urllib.parse.unquote(sub.attrib["src"]).split("#", 1)[0]
                                if label and src:
                                    full_src = posixpath.normpath(posixpath.join(ncx_dir, src)) if ncx_dir else src
                                    toc_titles.setdefault(full_src, label)
                    except Exception:
                        pass

        # 按 spine 顺序读取正文文档
        spine_ids: list[str] = []
        for elem in opf_root.iter():
            if elem.tag.split("}")[-1].lower() == "itemref":
                idref = elem.attrib.get("idref", "")
                if idref and elem.attrib.get("linear", "yes").lower() != "no":
                    spine_ids.append(idref)

        for idx, item_id in enumerate(spine_ids, start=1):
            if item_id not in manifest:
                continue
            href, media_type, _ = manifest[item_id]
            if href not in names:
                continue
            if "html" not in media_type.lower() and not href.lower().endswith((".xhtml", ".html", ".htm")):
                continue

            raw_html = zf.read(href).decode("utf-8", errors="replace")
            parser = _StrictProseHTMLParser()
            parser.feed(raw_html)
            parser.close()

            chapter_title = toc_titles.get(href, "")
            blocks: list[ProseBlock] = []
            for kind, level, raw_text in parser.blocks:
                if CAPTION_OR_META_LINE_RE.match(raw_text) or FOOTNOTE_DEF_LINE_RE.match(raw_text):
                    continue
                cleaned = normalize_spoken_chinese(
                    clean_inline_markdown_and_noise(raw_text),
                    custom_dict,
                    is_heading=(kind == "heading"),
                )
                if not cleaned:
                    continue
                if kind == "heading":
                    if not chapter_title:
                        chapter_title = cleaned
                    h_lv = 1 if (not blocks and level <= 2) else 2
                    blocks.append(ProseBlock(block_type="heading", text=cleaned, heading_level=h_lv))
                else:
                    if kind == "body" and looks_like_bibliography_paragraph(cleaned):
                        continue
                    blocks.append(ProseBlock(block_type=kind, text=cleaned, heading_level=0))

            if not chapter_title:
                chapter_title = f"第{idx}章"
            if is_skip_chapter_title(chapter_title):
                continue
            if not any(b.block_type in ("body", "quote") for b in blocks):
                continue
            if not blocks or blocks[0].block_type != "heading":
                blocks.insert(0, ProseBlock(block_type="heading", text=chapter_title, heading_level=1))
            chapters.append(RawChapter(title=chapter_title, blocks=blocks))

    return chapters, meta


def parse_chapter_folder_to_chapters(
    folder: Path,
    custom_dict: dict[str, str] | None = None,
) -> list[RawChapter]:
    """解析分章文件夹（自然排序每个 .txt / .md 文件为一章）。"""
    files = sorted(
        [p for p in folder.iterdir() if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in TEXT_EXTS],
        key=lambda p: natural_sort_key(p.name),
    )
    if not files:
        raise FileNotFoundError(f"❌ 分章目录中未找到任何 .txt / .md 文件: {folder}")

    chapters: list[RawChapter] = []
    for fpath in files:
        content = read_text_with_encoding_fallback(fpath)
        stem_title = re.sub(r"^\d+[_\-\s.]+", "", fpath.stem).strip() or fpath.stem
        if fpath.suffix.lower() in (".md", ".markdown"):
            parsed = parse_markdown_to_chapters(content, default_title=stem_title, custom_dict=custom_dict)
        else:
            parsed = parse_txt_to_chapters(content, default_title=stem_title, custom_dict=custom_dict)
        for ch in parsed:
            if not is_skip_chapter_title(ch.title):
                chapters.append(ch)
    return chapters


def split_paragraph_into_sentences(text: str) -> list[str]:
    """按中英文句末标点切句，保持成对引号/括号不被粗暴截断。"""
    sentences: list[str] = []
    buf: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        buf.append(ch)
        is_end = ch in SENTENCE_END_CHARS
        # 避免把英文小数/缩写（如 3.14 / Dr. / U.S.）当作句末
        if ch == "." and i > 0 and i + 1 < n and text[i + 1] == " ":
            prev_word = "".join(buf[-5:-1])
            if not re.search(r"(?:Mr|Ms|Dr|Prof|Vol|No|Fig|Eq|St|\d)$", prev_word, re.IGNORECASE):
                is_end = True
        if is_end:
            # 吸收紧跟在句末标点后面的右引号/右括号
            while i + 1 < n and text[i + 1] in CLOSING_QUOTES:
                i += 1
                buf.append(text[i])
            seg = "".join(buf).strip()
            if seg:
                sentences.append(seg)
            buf = []
        i += 1

    rem = "".join(buf).strip()
    if rem:
        sentences.append(rem)
    return sentences


def split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    """若单句超过 max_chars，优先按逗号/分号/冒号/顿号在自然停顿处切分。"""
    if len(sentence) <= max_chars:
        return [sentence]

    parts: list[str] = []
    remaining = sentence.strip()
    while len(remaining) > max_chars:
        window = remaining[: max_chars + 1]
        cut = -1
        # 从目标长度向回找最佳子句停顿点（至少保留 40% 长度，避免切出碎片）
        min_cut = max(12, int(max_chars * 0.4))
        for idx in range(len(window) - 1, min_cut - 1, -1):
            if window[idx] in CLAUSE_BREAK_CHARS:
                cut = idx + 1
                while cut < len(remaining) and remaining[cut] in CLOSING_QUOTES:
                    cut += 1
                break
        if cut == -1:
            # 找不到中文标点则找英文空格，避免切断英文单词
            sp = window.rfind(" ", min_cut)
            cut = sp + 1 if sp != -1 else max_chars
        piece = remaining[:cut].strip()
        if piece:
            parts.append(piece)
        remaining = remaining[cut:].strip()
    if remaining:
        parts.append(remaining)
    return parts


def chunk_block_text(text: str, *, min_chars: int, target_chars: int, max_chars: int) -> list[str]:
    """将单个正文/引用块按完整语义句群切分为适合 Rolling ICL (8–15s) 的文本块。"""
    sentences: list[str] = []
    for sent in split_paragraph_into_sentences(text):
        sentences.extend(split_long_sentence(sent, max_chars))

    if not sentences:
        return []

    chunks: list[str] = []
    cur = ""
    for sent in sentences:
        if not cur:
            cur = sent
            continue
        # 若当前块未达目标长度，或合并后不超过上限，优先合并避免碎片朗读
        sep = " " if (cur[-1].isascii() and cur[-1].isalnum() and sent[0].isascii() and sent[0].isalnum()) else ""
        candidate = f"{cur}{sep}{sent}"
        if len(candidate) <= target_chars or (len(cur) < min_chars and len(candidate) <= max_chars):
            cur = candidate
        else:
            chunks.append(cur)
            cur = sent
    if cur:
        # 尾部极短残留句尝试与上一块合并（不超 max_chars + 15 的宽松上限）
        if chunks and len(cur) < max(14, min_chars // 2) and len(chunks[-1]) + len(cur) <= max_chars + 15:
            chunks[-1] = chunks[-1] + cur
        else:
            chunks.append(cur)
    return chunks


def choose_chunk_language(text: str, force_language: str = "auto") -> str:
    """按块智能选择 Qwen3-TTS 的 language 参数：含英文术语用 Auto，纯中文用 Chinese。"""
    fl = force_language.strip()
    if fl and fl.lower() != "auto":
        return fl
    if ENGLISH_WORD_RE.search(text):
        return "Auto"
    if CJK_CHAR_RE.search(text):
        return "Chinese"
    return "Auto"


def build_rolling_plan_for_chapter(
    chapter_idx: int,
    chapter: RawChapter,
    *,
    has_secondary_voice: bool,
    min_chars: int,
    target_chars: int,
    max_chars: int,
    rolling_window: int,
    force_language: str,
) -> dict[str, Any]:
    """为单章生成带双音色、分级停顿与严格 Rolling ICL 链拓扑的合成计划。"""
    chapter_id = f"ch{chapter_idx:04d}"
    chunks: list[dict[str, Any]] = []

    chain_seq = 0
    cur_chain_id = ""
    cur_chain_pos = 0
    cur_chain_role = ""
    cur_chain_block_type = ""
    chunk_counter = 0

    def _start_new_chain(role: str, btype: str) -> tuple[str, int]:
        nonlocal chain_seq, cur_chain_id, cur_chain_pos, cur_chain_role, cur_chain_block_type
        chain_seq += 1
        cur_chain_id = f"{chapter_id}_g{chain_seq:04d}"
        cur_chain_pos = 0
        cur_chain_role = role
        cur_chain_block_type = btype
        return cur_chain_id, 0

    n_blocks = len(chapter.blocks)
    for b_idx, block in enumerate(chapter.blocks):
        next_block = chapter.blocks[b_idx + 1] if b_idx + 1 < n_blocks else None
        is_secondary = has_secondary_voice and block.block_type in ("heading", "quote")
        voice_role = "secondary" if is_secondary else "narrator"

        if block.block_type == "heading":
            # 标题独立成链，锚定在主/辅参考音频，发音庄重清晰
            pieces = split_long_sentence(block.text, max_chars)
        else:
            pieces = chunk_block_text(
                block.text,
                min_chars=min_chars,
                target_chars=target_chars,
                max_chars=max_chars,
            )

        for p_idx, piece in enumerate(pieces):
            is_last_in_block = p_idx == len(pieces) - 1
            chunk_counter += 1
            chunk_id = f"{chapter_id}_c{chunk_counter:05d}"

            # 判定是否需要开启新的 Rolling ICL 链（重置回主锚点）
            need_reset = (
                not cur_chain_id
                or block.block_type == "heading"
                or cur_chain_block_type == "heading"
                or voice_role != cur_chain_role
                or block.block_type != cur_chain_block_type
                or cur_chain_pos >= rolling_window
            )
            if need_reset:
                chain_id, chain_pos = _start_new_chain(voice_role, block.block_type)
            else:
                chain_id = cur_chain_id
                chain_pos = cur_chain_pos
            cur_chain_pos += 1

            # 计算块尾语义停顿（毫秒）
            if not is_last_in_block:
                pause_ms = 220
            elif block.block_type == "heading":
                pause_ms = 1100 if block.heading_level <= 1 else 850
            elif next_block is not None and next_block.block_type == "heading":
                pause_ms = 900
            elif block.block_type == "quote" or (next_block is not None and next_block.block_type == "quote"):
                pause_ms = 580
            else:
                pause_ms = 620

            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "chapter_idx": chapter_idx,
                    "block_idx": b_idx,
                    "block_type": block.block_type,
                    "heading_level": block.heading_level,
                    "voice_role": voice_role,
                    "text": piece,
                    "char_count": len(piece),
                    "language": choose_chunk_language(piece, force_language),
                    "chain_id": chain_id,
                    "chain_pos": chain_pos,
                    "pause_after_ms": pause_ms,
                }
            )

    return {
        "chapter_idx": chapter_idx,
        "chapter_id": chapter_id,
        "title": chapter.title,
        "chunk_count": len(chunks),
        "char_count": sum(c["char_count"] for c in chunks),
        "chain_count": chain_seq,
        "chunks": chunks,
    }


def slice_preview_chapters(chapters: list[RawChapter], max_chars: int) -> list[RawChapter]:
    """为 --preview 试听模式截取约 2 分钟代表性片段（优先同时涵盖标题 + 正文 + 首个引用块）。"""
    if not chapters:
        return []
    first = chapters[0]
    selected: list[ProseBlock] = []
    used = 0
    has_quote = False

    for b in first.blocks:
        if used >= max_chars and selected:
            break
        if b.block_type == "quote":
            has_quote = True
        selected.append(b)
        used += len(b.text)

    # 若首章前 max_chars 内不含引用块，则从全书搜寻首个引用块附在试听末尾以验证双音色切换
    if not has_quote:
        for ch in chapters:
            for b in ch.blocks:
                if b.block_type == "quote" and len(b.text) <= 220:
                    selected.append(b)
                    has_quote = True
                    break
            if has_quote:
                break

    return [RawChapter(title=f"[试听预览] {first.title}", blocks=selected)]


def probe_audio_duration(audio_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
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
        return float(res.stdout.strip())
    except ValueError:
        return 0.0


def find_voice_audio_file(voice_dir: Path) -> Path:
    if not voice_dir.is_dir():
        raise FileNotFoundError(
            f"❌ 找不到音色目录: {voice_dir}\n"
            f"👉 请在 Google Drive 音色库下创建该目录并放入 5–15 秒干净参考音频（如 ref.wav）及可选 ref.txt。"
        )
    for preferred in ("ref.wav", "ref.mp3", "ref.m4a", "ref.flac", "ref.ogg"):
        cand = voice_dir / preferred
        if cand.is_file():
            return cand
    audio_files = sorted(
        [p for p in voice_dir.iterdir() if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in AUDIO_EXTS],
        key=lambda p: natural_sort_key(p.name),
    )
    if not audio_files:
        raise FileNotFoundError(f"❌ 音色目录 {voice_dir} 中未找到参考音频文件 ({', '.join(AUDIO_EXTS)})。")
    return audio_files[0]


def preprocess_reference_audio(src_audio: Path, dst_wav: Path) -> float:
    """将参考音频转为 24kHz 单声道 PCM WAV，温柔去除首尾死静音并做 -18 LUFS 标准化。"""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = dst_wav.with_suffix(".tmp.wav")
    tmp_wav.unlink(missing_ok=True)

    # 仅去除明显死静音（-45dB），保留自然呼吸与完整语素；再标准化到 -18 LUFS
    af_filter = (
        "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-45dB:"
        "detection=peak,"
        "areverse,"
        "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-45dB:"
        "detection=peak,"
        "areverse,"
        "loudnorm=I=-18:TP=-1.5:LRA=11"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_audio),
        "-ac",
        "1",
        "-ar",
        "24000",
        "-af",
        af_filter,
        "-c:a",
        "pcm_s16le",
        str(tmp_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not tmp_wav.exists() or probe_audio_duration(tmp_wav) < 0.5:
        # 若静音裁剪过于激进，回退至仅重采样 + 响度均衡
        fallback_cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_audio),
            "-ac",
            "1",
            "-ar",
            "24000",
            "-af",
            "loudnorm=I=-18:TP=-1.5:LRA=11",
            "-c:a",
            "pcm_s16le",
            str(tmp_wav),
        ]
        subprocess.run(fallback_cmd, check=True)
    tmp_wav.replace(dst_wav)
    return probe_audio_duration(dst_wav)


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


def configure_huggingface_auth(*, tag: str = "Cell2", verbose: bool = True) -> dict[str, Any]:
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


def transcribe_ref_audio_with_asr(audio_wav: Path) -> str:
    """使用 faster-whisper 自动转写参考音频，供缺少手写 ref.txt 时开启完整 ICL 模式。"""
    configure_huggingface_auth(tag="Cell2", verbose=True)
    from faster_whisper import WhisperModel

    print(
        f"🎙️ [Cell2] 未提供 ref.txt，正在加载 faster-whisper ({ASR_MODEL_SIZE}, {ASR_DEVICE}/{ASR_COMPUTE_TYPE}) 自动转写参考音频...",
        flush=True,
    )
    model = WhisperModel(ASR_MODEL_SIZE, device=ASR_DEVICE, compute_type=ASR_COMPUTE_TYPE)
    segments, info = model.transcribe(str(audio_wav), beam_size=5, vad_filter=True)
    text = "".join(seg.text for seg in segments).strip()
    if not text:
        raise RuntimeError(f"❌ ASR 未能从参考音频识别出有效文本，请检查音频质量或手动提供 ref.txt: {audio_wav}")
    print(f"📝 [Cell2] 自动转写完成 (lang={getattr(info, 'language', 'unknown')}): {text}", flush=True)
    return text


def prepare_voice_profile(
    voice_name: str,
    role: str,
    voices_root: Path,
    job_voices_dir: Path,
) -> dict[str, Any]:
    """预处理单路音色参考音频，并获取或自动生成逐字稿 ref_text。"""
    voice_dir = voices_root / voice_name
    src_audio = find_voice_audio_file(voice_dir)
    dst_wav = job_voices_dir / f"{role}_{voice_name}_24k.wav"
    duration = preprocess_reference_audio(src_audio, dst_wav)

    if duration < 3.0 or duration > 18.0:
        print(
            f"⚠️ [Cell2] 音色 `{voice_name}` 参考音频时长为 {duration:.1f}s（Qwen3-TTS 最佳区间为 5–15 秒）。",
            flush=True,
        )

    manual_txt = voice_dir / "ref.txt"
    auto_txt = voice_dir / "ref.auto.txt"
    auto_meta = voice_dir / ".ref.auto.meta.json"
    src_sig = {"name": src_audio.name, "size": src_audio.stat().st_size, "mtime": int(src_audio.stat().st_mtime)}

    ref_text = ""
    ref_source = ""
    if manual_txt.is_file():
        ref_text = read_text_with_encoding_fallback(manual_txt).strip()
        ref_source = "manual_ref.txt"
    elif auto_txt.is_file() and auto_meta.is_file():
        try:
            cached = json.loads(auto_meta.read_text(encoding="utf-8"))
            if cached == src_sig:
                ref_text = auto_txt.read_text(encoding="utf-8").strip()
                ref_source = "cached_ref.auto.txt"
        except Exception:
            pass

    if not ref_text:
        ref_text = transcribe_ref_audio_with_asr(dst_wav)
        ref_source = "asr_generated"
        try:
            auto_txt.write_text(ref_text + "\n", encoding="utf-8")
            auto_meta.write_text(json.dumps(src_sig, ensure_ascii=False), encoding="utf-8")
            print(f"💾 [Cell2] 已缓存自动转写文本到云盘音色目录: {auto_txt}", flush=True)
        except OSError as exc:
            print(f"⚠️ [Cell2] 写入云盘缓存 ref.auto.txt 失败（不影响本次任务）: {exc}", flush=True)

    print(
        f"🔊 [Cell2] 音色就绪 [{role}] `{voice_name}` | 时长={duration:.2f}s | 文本来源={ref_source} | "
        f"ref_text={ref_text[:40]}{'...' if len(ref_text) > 40 else ''}",
        flush=True,
    )
    return {
        "role": role,
        "voice_name": voice_name,
        "source_audio": str(src_audio),
        "processed_wav": str(dst_wav),
        "duration_s": round(duration, 3),
        "ref_text": ref_text,
        "ref_text_source": ref_source,
    }


def export_preview_script(plan: dict[str, Any], out_path: Path) -> None:
    """导出清洗与分块后的朗读稿 Markdown，便于 --preview 本地直观验收清洗质量与双音色划分。"""
    lines = [
        f"# 朗读稿预览: {plan['metadata']['title']}",
        "",
        f"- 主讲音色: `{plan['voices']['narrator']['voice_name']}`",
        f"- 辅助音色(标题/引用): `{plan['voices']['secondary']['voice_name'] if plan['voices'].get('secondary') else '(沿用主讲)'}`",
        f"- 滚动链上限: `K={plan['config']['rolling_window']}`",
        "",
    ]
    for ch in plan["chapters"]:
        lines.append(f"## {ch['title']} ({ch['chunk_count']} 块, {ch['char_count']} 字)")
        lines.append("")
        for c in ch["chunks"]:
            role_tag = "辅助音色" if c["voice_role"] == "secondary" else "主讲"
            anchor_tag = "主锚点" if c["chain_pos"] == 0 else f"滚动+{c['chain_pos']}"
            lines.append(
                f"- `{c['chunk_id']}` [{c['block_type']} | {role_tag} | {anchor_tag} | lang={c['language']} | "
                f"pause={c['pause_after_ms']}ms]: {c['text']}"
            )
        lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.monotonic()
    configure_huggingface_auth(tag="Cell2", verbose=False)
    if not INPUT_PATH:
        raise ValueError("❌ 未指定 INPUT_PATH 环境变量。")

    input_path = Path(INPUT_PATH)
    if not input_path.exists():
        raise FileNotFoundError(f"❌ 找不到输入文件或分章目录: {input_path}")

    JOB_DIR.mkdir(parents=True, exist_ok=True)
    plan_file = JOB_DIR / ("preview_plan.json" if PREVIEW_MODE else "book_plan.json")

    # 非试听且未强制重规划时，若已有匹配当前参数与音色的 book_plan.json，直接幂等复用保证断点 chunk_id 一致
    if not PREVIEW_MODE and not FORCE_REPLAN and plan_file.is_file():
        try:
            existing = json.loads(plan_file.read_text(encoding="utf-8"))
            ex_cfg = existing.get("config", {})
            ex_meta = existing.get("metadata", {})
            ex_voices = existing.get("voices", {})
            ex_sec = (ex_voices.get("secondary") or {}).get("voice_name", "")
            same_source = ex_meta.get("source_path") == str(input_path)
            same_voices = (
                (ex_voices.get("narrator") or {}).get("voice_name") == VOICE_NAME
                and ex_sec == (SECONDARY_VOICE_NAME if SECONDARY_VOICE_NAME != VOICE_NAME else "")
            )
            same_chunking = (
                ex_cfg.get("rolling_window") == ROLLING_WINDOW
                and ex_cfg.get("chunk_max_chars") == CHUNK_MAX_CHARS
                and ex_cfg.get("chunk_target_chars") == CHUNK_TARGET_CHARS
                and ex_cfg.get("force_language") == FORCE_LANGUAGE
            )
            wavs_ok = Path((ex_voices.get("narrator") or {}).get("processed_wav", "")).is_file() and (
                not ex_sec or Path((ex_voices.get("secondary") or {}).get("processed_wav", "")).is_file()
            )
            if same_source and same_voices and same_chunking and wavs_ok:
                print(
                    f"♻️ [Cell2] 检测到匹配的已有规划文件，直接复用以保持断点续传一致性: {plan_file} "
                    f"({existing['stats']['total_chapters']} 章, {existing['stats']['total_chunks']} 块)",
                    flush=True,
                )
                return
        except Exception as exc:
            print(f"⚠️ [Cell2] 读取已有规划文件异常，将重新生成: {exc}", flush=True)

    print(
        f"📚 [Cell2] 开始解析与规划: {input_path} -> {JOB_DIR} | "
        f"voice={VOICE_NAME} | secondary={SECONDARY_VOICE_NAME or '(none)'} | "
        f"preview={PREVIEW_MODE} | rolling_window={ROLLING_WINDOW}",
        flush=True,
    )

    custom_dict = load_pronunciation_dict(input_path, JOB_DIR)
    book_meta: dict[str, Any] = {
        "title": BOOK_TITLE_OVERRIDE or input_path.stem,
        "author": BOOK_AUTHOR_OVERRIDE,
        "cover_path": None,
        "source_path": str(input_path),
    }

    if input_path.is_dir():
        raw_chapters = parse_chapter_folder_to_chapters(input_path, custom_dict=custom_dict)
    elif input_path.suffix.lower() == ".epub":
        raw_chapters, epub_meta = parse_epub_to_chapters(input_path, JOB_DIR, custom_dict=custom_dict)
        if not BOOK_TITLE_OVERRIDE and epub_meta.get("title"):
            book_meta["title"] = epub_meta["title"]
        if not BOOK_AUTHOR_OVERRIDE and epub_meta.get("author"):
            book_meta["author"] = epub_meta["author"]
        book_meta["cover_path"] = epub_meta.get("cover_path")
    elif input_path.suffix.lower() in (".md", ".markdown"):
        md_text = read_text_with_encoding_fallback(input_path)
        raw_chapters = parse_markdown_to_chapters(md_text, default_title=book_meta["title"], custom_dict=custom_dict)
    else:
        txt_text = read_text_with_encoding_fallback(input_path)
        raw_chapters = parse_txt_to_chapters(txt_text, default_title=book_meta["title"], custom_dict=custom_dict)

    if not raw_chapters:
        raise RuntimeError(f"❌ 严格纯正文提取后未得到任何有效章节，请检查源文件格式或内容: {input_path}")

    if PREVIEW_MODE:
        indexed_chapters = [(1, ch) for ch in slice_preview_chapters(raw_chapters, PREVIEW_MAX_CHARS)]
    else:
        # 始终保留全书稳定 1-indexed 章节序号，CHAPTER_SELECTION 由 Cell3 按序号筛选，避免局部重跑错位
        indexed_chapters = list(enumerate(raw_chapters, start=1))
        if CHAPTER_SELECTION:
            valid_sel = parse_chapter_selection(CHAPTER_SELECTION, len(raw_chapters))
            if not valid_sel:
                raise ValueError(
                    f"❌ CHAPTER_SELECTION={CHAPTER_SELECTION!r} 未匹配任何有效章节（全书共 {len(raw_chapters)} 章）。"
                )

    # 准备双音色参考音频
    job_voices_dir = JOB_DIR / "voices"
    voices: dict[str, Any] = {
        "narrator": prepare_voice_profile(VOICE_NAME, "narrator", DRIVE_VOICES_DIR, job_voices_dir),
        "secondary": None,
    }
    if SECONDARY_VOICE_NAME and SECONDARY_VOICE_NAME != VOICE_NAME:
        voices["secondary"] = prepare_voice_profile(
            SECONDARY_VOICE_NAME,
            "secondary",
            DRIVE_VOICES_DIR,
            job_voices_dir,
        )

    has_secondary = voices["secondary"] is not None
    planned_chapters = [
        build_rolling_plan_for_chapter(
            idx,
            ch,
            has_secondary_voice=has_secondary,
            min_chars=CHUNK_MIN_CHARS,
            target_chars=CHUNK_TARGET_CHARS,
            max_chars=CHUNK_MAX_CHARS,
            rolling_window=ROLLING_WINDOW,
            force_language=FORCE_LANGUAGE,
        )
        for idx, ch in indexed_chapters
    ]

    total_chars = sum(c["char_count"] for c in planned_chapters)
    total_chunks = sum(c["chunk_count"] for c in planned_chapters)
    total_chains = sum(c["chain_count"] for c in planned_chapters)
    secondary_chunks = sum(
        1 for ch in planned_chapters for ck in ch["chunks"] if ck["voice_role"] == "secondary"
    )

    plan = {
        "schema_version": 1,
        "preview_mode": PREVIEW_MODE,
        "metadata": book_meta,
        "config": {
            "chunk_min_chars": CHUNK_MIN_CHARS,
            "chunk_target_chars": CHUNK_TARGET_CHARS,
            "chunk_max_chars": CHUNK_MAX_CHARS,
            "rolling_window": ROLLING_WINDOW,
            "force_language": FORCE_LANGUAGE,
            "chapter_selection": CHAPTER_SELECTION,
        },
        "stats": {
            "total_chapters": len(planned_chapters),
            "total_chars": total_chars,
            "total_chunks": total_chunks,
            "total_chains": total_chains,
            "secondary_voice_chunks": secondary_chunks,
            "estimated_audio_minutes": round(total_chars / 230.0, 1),
        },
        "voices": voices,
        "chapters": planned_chapters,
    }

    tmp_plan = plan_file.with_suffix(".json.tmp")
    tmp_plan.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_plan.replace(plan_file)

    if PREVIEW_MODE:
        export_preview_script(plan, JOB_DIR / "preview" / "preview_script.md")

    print(
        f"✅ [Cell2] 规划完成: {len(planned_chapters)} 章 | {total_chars:,} 字 | {total_chunks:,} 块 | "
        f"{total_chains:,} 条滚动链 | 辅助音色块={secondary_chunks} | "
        f"预估音频约 {plan['stats']['estimated_audio_minutes']:.1f} 分钟 "
        f"(耗时 {time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    print(f"💾 [Cell2] 计划文件已保存: {plan_file}", flush=True)


if __name__ == "__main__":
    main()
