# MinerU 4.0 Colab CLI OCR Pipeline

在本地通过 `google-colab-cli`（`colab` 命令）调度 Google Colab GPU 运行时，自动挂载 Google Drive 模型、分批执行 MinerU 4.0 OCR、合并结果并下载解压到本地。

## 目录结构

| 文件/目录 | 说明 |
| :--- | :--- |
| `run_ocr.py` | 本地主控 CLI 脚本（仅依赖 Python 标准库） |
| `Cell1.py` | 云端 Step 1：校验 Drive 挂载并安装 `uv` 与 `mineru[full]>=4.0,<5` |
| `Cell2.py` | 云端 Step 2：将云盘模型原子拷贝至本地高速盘并配置隔离 cuDNN Hook |
| `Cell3.py` | 云端 Step 3：分批解析 PDF 为 ZIP（自动探测页数、支持断点续传） |
| `Cell4.py` | 云端 Step 4：按页码数值顺序安全合并为 `full_book.md` 与 `images/` |
| `log/` | 自动生成的运行日志目录（含 `latest.log` 软链接） |
| `ocr_outputs/` | 默认本地下载解压输出目录（每个 PDF 独立子目录） |

## 前置条件

1. 本地已安装并登录 `google-colab-cli`：
   ```bash
   uv tool install google-colab-cli
   # 或 pip install google-colab-cli
   ```
   > 如 `colab` 不在默认 `PATH` 中，可通过 `--colab-bin /path/to/colab` 或环境变量 `COLAB_BIN` 指定。
2. Google Drive 中已准备好 MinerU 模型目录（默认 `/content/drive/MyDrive/mineru_home/models`）以及待 OCR 的 PDF 文件。

## 常用命令示例

```bash
# 1. 交互模式（支持输入文件名、云盘目录，或输入 ls 浏览云盘 PDF 后按序号/all 选择）
python3 run_ocr.py

# 2. 直接指定 Google Drive 根目录下的 PDF 文件名
python3 run_ocr.py 预代数_5_8.pdf

# 3. 直接指定 Google Drive 目录（仅扫描该当前目录下所有 PDF，不递归子目录，逐个 OCR）
python3 run_ocr.py books/
python3 run_ocr.py /content/drive/MyDrive/books -o ./my_results --stop

# 4. 批量处理多个 PDF 或目录，指定输出目录，全部完成后自动释放 GPU
python3 run_ocr.py books/math.pdf /content/drive/MyDrive/physics.pdf -o ./my_results --stop

# 5. 预览完整命令与路径映射（不实际启动 Colab）
python3 run_ocr.py 预代数_5_8.pdf --dry-run

# 6. 列出 Google Drive 中的 PDF 文件
python3 run_ocr.py --list-drive

# 7. 上次已跑完 OCR 仅下载中断：跳过 Cell3，直接合并并重新拉取到本地
python3 run_ocr.py 预代数_5_8.pdf --download-only

# 8. 自定义抢卡重试次数与间隔，或指定自动备选 GPU 顺序
python3 run_ocr.py 预代数_5_8.pdf --gpu L4 --gpu-retries 5 --gpu-retry-delay 15
python3 run_ocr.py 预代数_5_8.pdf --gpu L4 --gpu-fallback T4,A100

# 9. 单独关闭保持中的会话释放 GPU
python3 run_ocr.py --stop
```

## 核心机制说明

### 1. 会话复用与 GPU 抢卡重试
- 默认复用会话 `-s mineru`：若探测到 Drive、MinerU 与本地模型已就绪，会自动跳过 `Cell1.py` / `Cell2.py`。
- 任务完成后默认保持会话方便连续处理后续文件；传入 `--stop` 可自动释放 GPU。
- 新建会话抢不到 GPU 时：
  - 默认自动重试 **3 次**，每次间隔 **10 秒**（可通过 `--gpu-retries` / `--gpu-retry-delay` 调整）；抢卡失败的堆栈仅写入日志，不在控制台刷屏。
  - 认证失败会立即中止；GPU 名称无效会跳过剩余重试。
  - 多次重试仍失败时，若配置了 `--gpu-fallback` 会按顺序自动切换；未配置或全部备选耗尽时，会展示 Colab CLI 支持的 GPU 列表（`T4`、`L4`、`A100`、`H100`、`G4` 及 `none`）并询问是否更换 GPU、输入 `r` 续试当前 GPU 或退出。
- `colab exec` WebSocket 断连自愈：
  - 若远程执行期间遇到 `google-colab-cli` 的 `RuntimeError: Connection was lost.` 且子进程挂起超过 5 秒，脚本会自动终止僵死进程并默认重连重试最多 **3 次**（可通过 `--exec-retries` / `--exec-retry-delay` 调整）。

### 2. 云盘断点续传与本地输出
- 云盘中间文件默认按任务名隔离存放在：
  - 批次 ZIP：`/content/drive/MyDrive/mineru_ocr_jobs/<任务名>/zips/`（中断重跑自动跳过已完成且校验通过的批次）
  - 合并结果：`/content/drive/MyDrive/mineru_ocr_jobs/<任务名>/merged/`
- 合并完成后在 Colab `/tmp` 单包压缩下载，本地自动安全解压至 `<local-out>/<任务名>/`（包含 `full_book.md` 和 `images/`）。

### 3. 全链路日志（便于排障与 AI 分析）
- 每次运行自动在 `log/` 目录（不存在自动创建）写入完整日志，并更新 `log/latest.log` 软链接。
- **命名规则**：`<YYYYMMDD_HHMMSS>_<session>_<target>[_dryrun].log`
  - 单文件：`20261204_225501_mineru_预代数_5_8.log`
  - 多文件：`20261204_225501_mineru_预代数_5_8_etc2.log`
  - 交互模式选定 PDF 后自动重命名为对应任务名。
- 日志完整记录启动参数、任务路径规划、每条 `colab` 命令与耗时、云端 `Cell1~4` 原始流式输出、GPU 抢卡记录、异常堆栈及文末运行汇总 JSON。可通过 `--log-dir` 修改目录或 `--no-log` 关闭。

## 常用参数与环境变量

| 参数 | 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `-s, --session` | `COLAB_SESSION` | `mineru` | Colab 会话名 |
| `--gpu` | `COLAB_GPU` | `L4` | GPU 类型（`T4`/`L4`/`A100`/`H100`/`G4`/`none`） |
| `--gpu-retries` | `COLAB_GPU_RETRIES` | `3` | 单 GPU 最大抢卡尝试次数 |
| `--gpu-retry-delay` | `COLAB_GPU_RETRY_DELAY` | `10` | 两次抢卡尝试间隔秒数 |
| `--gpu-fallback` | `COLAB_GPU_FALLBACK` | 空 | 自动备选 GPU 列表（逗号分隔，如 `T4,A100`） |
| `--exec-retries` | `COLAB_EXEC_RETRIES` | `3` | `colab exec` 遇 WebSocket 断连时的最大尝试次数 |
| `--exec-retry-delay` | `COLAB_EXEC_RETRY_DELAY` | `5` | WebSocket 断连重连前等待秒数 |
| `-o, --local-out` | — | `./ocr_outputs` | 本地解压输出根目录 |
| `--drive-root` | `DRIVE_ROOT` | `/content/drive/MyDrive` | 相对文件名补全用的云盘根目录 |
| `--drive-work-root` | `DRIVE_WORK_ROOT` | `/content/drive/MyDrive/mineru_ocr_jobs` | 云盘中间批次与合并目录根路径 |
| `--drive-models-dir` | `DRIVE_MODELS_DIR` | `/content/drive/MyDrive/mineru_home/models` | 云盘 MinerU 模型目录 |
| `--batch-size` | — | `192` | `Cell3.py` 每批解析页数 |
| `--tier` / `--ocr-mode` | — | `advanced` / `ocr` | MinerU 解析档位与 OCR 模式 |
| `--log-dir` / `--no-log` | `MINERU_LOG_DIR` | `./log` | 日志输出目录 / 禁用日志文件 |
| `--colab-bin` | `COLAB_BIN` | `colab` | `colab` CLI 可执行文件路径 |
