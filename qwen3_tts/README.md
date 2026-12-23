# Qwen3-TTS 长篇有声书 Colab Pipeline

基于 **Google Colab GPU** 与 HuggingFace 上的 **`Qwen/Qwen3-TTS-12Hz-1.7B-Base`**，针对 **30 万–50 万字中文非虚构/社科/历史/学术/技术书籍** 打造的高连贯度、可断点续传有声书生产流水线。

沿用 `minerU4/` 架构：本地通过纯标准库 CLI（`run_tts.py` + `google-colab-cli`）全自动调度，云端四个独立脚本 `Cell1.py ~ Cell4.py` 同时也完全兼容直接复制到 Colab 网页端运行。

---

## 目录结构

| 文件/目录 | 说明 |
| :--- | :--- |
| `run_tts.py` | 本地主控 CLI（仅依赖 Python 标准库：抢卡/备选切换、Drive 挂载、`.env` 读取与 `HF_TOKEN` 脱敏透传、断连自愈、交互选书/选音色、`--preview`、局部重跑、日志汇总） |
| `Cell1.py` | 云端 Step 1：校验 Drive 挂载、安装系统 `ffmpeg`/`sox` 与 Python 依赖、探测 GPU 并生成硬件配置档案 |
| `Cell2.py` | 云端 Step 2：`.txt`/`.md`/`.epub`/分章目录解析、**严格纯正文提取**、双音色参考音频预处理与缺省 ASR 转写、生成 Rolling ICL 规划 `book_plan.json` |
| `Cell3.py` | 云端 Step 3：直连 HF 加载 `Qwen/Qwen3-TTS-12Hz-1.7B-Base`、**锁定声纹的严格 Rolling ICL + 跨链 Batch**、**两级质检（声学+ASR）**、增量检查点同步与分章 `-16 LUFS` AAC `.m4a` 母带压制 |
| `Cell4.py` | 云端 Step 4：通过 `ffmpeg -c:a copy` 无损封装内嵌章节书签与封面的整书 `.m4b`，输出 `qc_report.json` 与 `summary.md` |
| `log/` | 自动生成的运行日志目录（含 `latest.log` 软链） |
| `tts_outputs/` | 默认本地试听音频、清洗对照稿与质检报告输出目录 |

---

## 前置准备

### 1. 本地安装并登录 `google-colab-cli`
```bash
uv tool install google-colab-cli
# 或 pip install google-colab-cli
```

### 2. （可选）配置本地 `.env` 透传 `HF_TOKEN`
若希望避免 Hugging Face 匿名下载限流或访问受限模型，可参考 `.env.example` 在本目录创建 `.env` 文件：

```bash
cp .env.example .env
# 编辑 .env，写入：
# HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

- `run_tts.py` 会自动读取环境变量或本地 `.env`（支持 `--env-file` 指定路径），将 `HF_TOKEN` 安全透传给云端 `Cell2.py` / `Cell3.py`，所有本地日志与 `--dry-run` 输出均自动脱敏。
- 通过 `run_tts.py`（非 Colab 网页 UI 模式）运行时，无论是否配置 `HF_TOKEN`，均会自动设置 `HF_SKIP_COLAB_SECRETS=1` 跳过 Colab Secrets 保险箱查询，避免 10 秒超时警告；若直接粘贴到 Colab 网页端运行，则默认保持兼容 Colab 网页 Secrets。

### 3. 在 Google Drive 准备好音色库目录
在 Google Drive 根目录下新建 `qwen3_tts_voices/`，按音色名建立子目录，放入 **5–15 秒** 干净、无背景音乐、语速平稳的参考音频（`.wav` / `.mp3` / `.m4a` / `.flac`）：

```text
Google Drive/MyDrive/
├── qwen3_tts_voices/
│   ├── narrator_male/        # 主讲音色（例如沉稳男声）
│   │   ├── ref.wav           # 5–15 秒干净参考音频
│   │   └── ref.txt           # 可选：与音频逐字一致的文本（不放则首次自动用本地 ASR 识别并缓存）
│   └── quote_female/         # 辅助音色（可选：用于章节标题与引用块）
│       ├── ref.wav
│       └── ref.txt
└── books/
    ├── 人类简史.epub
    └── 某学术专著_full_book.md
```

> **提示**：提供精准的 `ref.txt` 能最大化发挥 Qwen3-TTS 的完整 ICL 韵律克隆；若未提供，`Cell2.py` 会自动使用本地 CPU `faster-whisper` 识别一次并将 `ref.auto.txt` 缓存回该音色目录，后续不再重复识别。

---

## 常用命令示例

```bash
# 1. 查看 Google Drive 音色库与待转书籍
python3 run_tts.py --list-voices
python3 run_tts.py --list-drive books/

# 2. 交互模式（支持输入 ls 浏览书籍、voices 查看音色库）
python3 run_tts.py --voice narrator_male --secondary-voice quote_female

# 3. 强烈推荐：整书前先跑 --preview 试听前约 2 分钟（自动涵盖标题+正文+引用并拉回本地）
python3 run_tts.py books/人类简史.epub \
  --voice narrator_male --secondary-voice quote_female --preview

# 4. 正式合成整本 30–50 万字有声书（默认 L4，支持断点续传；成品留在 Drive，完成后自动释放 GPU）
python3 run_tts.py books/人类简史.epub \
  --voice narrator_male --secondary-voice quote_female \
  --gpu L4 --gpu-fallback A100,T4 --stop

# 5. 处理单本书的分章文件夹（包含 01_第一章.txt, 02_第二章.txt ...）
python3 run_tts.py books/国富论_分章/ --as-chapter-dir --voice narrator_male

# 6. 仅先合成第 1-3 章验证，或单章重做第 12 章并重新无损封装 .m4b
python3 run_tts.py books/人类简史.epub --voice narrator_male --chapters 1-3
python3 run_tts.py books/人类简史.epub --voice narrator_male --rerun-chapter 12

# 7. 将云盘已完成的整书 .m4b（或全套分章 .m4a + .m4b）拉回本地
python3 run_tts.py books/人类简史.epub --download-only --download
python3 run_tts.py books/人类简史.epub --download-only --download-all

# 8. 演练预览全部计划与 colab 命令（不消耗算力）
python3 run_tts.py books/人类简史.epub --voice narrator_male --dry-run

# 9. 手动释放保持中的 Colab GPU 会话
python3 run_tts.py --stop
```

---

## 核心技术机制

### 1. 严格纯正文提取（面向非虚构 / 学术 / OCR Markdown）
- **仅保留**：章节/小节标题（`heading`）、正文段落（`body`）、引用块（`quote`）。
- **静默剔除**：Markdown/HTML 表格、围栏代码块、LaTeX 公式（`$$...$$` / `$...$`）、图片与图注/表注（`图1-2` / `Table 1`）、脚注/尾注及行内脚标（`[1]` / `[^1]` / `①` / `（见图2）`）、裸 URL、孤立页码、参考文献/索引/目录/版权页附录。
- **口语规范化**：修复年份区间（`1949-1976年` -> `1949至1976年`）、数值范围与单位符号（`℃` -> `摄氏度`）；可选在书籍同目录或任务目录放置 `pronunciation.json`（`{"多音词": "替换词"}`）修正专有名词读音。

### 2. 锁定声纹的严格 Rolling ICL + 跨链并行 Batch
- **切块长度**：每块约 **45–85 字**（完整语义句群，约 10–18 秒），恰好落入 Qwen3-TTS 最佳参考音频窗，无需易出错的强制对齐切片。
- **连贯且不漂移**：链内相邻切块将上一段的 `(wav, text)` 编码为新的 `ref_code` 以无缝衔接语速、停顿与语气走势，同时将 `ref_spk_embedding` 锁定为主锚点声纹向量，并在换章、标题、引用双音色切换或每 `K=4` 块（`--rolling-window`）重置回主锚点。
- **跨链加速**：同一步骤内对多条独立滚动链做 GPU Batch 并行（自动按显存设定：T4=2、L4=6、A100=8、H100=10）；并按块智能切分语言（含英文术语用 `Auto`，纯中文用 `Chinese`）。

### 3. 两级质检与防误差传播（断链止损）
- **一级（全量声学规则，零显存）**：检查每块语速（字/秒范围）、异常静音占比、内部长停顿、削波爆音、低电平与尾音截断。
- **二级（可疑块 ASR 复检）**：触发一级可疑阈值时懒加载 CPU `int8` `faster-whisper`（零显存竞争，避开 cuDNN 冲突）核对字错率 CER（默认阈值 `0.28`，支持 `--asr-mode all|suspicious|off`）。
- **止损机制**：不合格块自动换 seed / 降温重试（最多 3 次，末次切回主锚点）；即使采用最优候选兜底，若未完全达标也强制断开该步滚动链，绝不把问题音频传给下一段。

### 4. 断点续传与云盘空间友好存储
- 云盘任务目录：`/content/drive/MyDrive/qwen3_tts_jobs/<书名>/`
  - `book_plan.json`：确定性切块与滚动链计划（跨会话复用保证断点精确对齐）
  - `checkpoints/chXXXX.tar`：仅在未完成章节期间定期同步（每 4 条滚动链约 1–2 分钟同步一次单包，避免数千小文件塞爆 Drive FUSE），断连最多丢 1–2 分钟进度
  - `chapters/0001_第一章.m4a`：每章完成两遍 `-16 LUFS` 响度标准化并压成 AAC `.m4a` 校验通过后，自动清理该章零散检查点
  - `<书名>.m4b`：无重编码拼接所有分章 `.m4a` 并内嵌完整章节书签与封面图
  - `qc_report.json` / `summary.md`：完整质检汇总报告（自动拉回本地一份）

---

## Colab 网页端直接运行方式

四个云端脚本完全独立，可直接按顺序粘贴到 Colab Notebook 的 4 个单元格运行（在 Cell 顶部或通过 `os.environ[...]` 设置参数，并将 `COLAB_AUTO_MOUNT_DRIVE=1` 传给 `Cell1.py` 即可）：
1. `Cell1.py`（环境与依赖）
2. `Cell2.py`（设置 `INPUT_PATH`、`JOB_DIR`、`VOICE_NAME`、`SECONDARY_VOICE_NAME`）
3. `Cell3.py`（设置 `JOB_DIR`，支持断线重跑自动续传）
4. `Cell4.py`（设置 `JOB_DIR`，封装 `.m4b` 与报告）
