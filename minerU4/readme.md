    # 1. 交互模式（支持输入文件名、相对路径，或输入 ls 浏览云盘 PDF 并按序号选择）
    python3 run_ocr.py

    # 2. 直接指定 Google Drive 根目录下的 PDF 文件名
    python3 run_ocr.py 预代数_5_8.pdf

    # 3. 批量处理多个 PDF，指定输出目录，全部完成后自动释放 GPU
    python3 run_ocr.py books/math.pdf /content/drive/MyDrive/physics.pdf -o
    ./my_results --stop

    # 4. 预览完整命令与路径映射（不实际启动 Colab）
    python3 run_ocr.py 预代数_5_8.pdf --dry-run

    # 5. 列出 Google Drive 中的 PDF 文件
    python3 run_ocr.py --list-drive

    # 6. 上次已跑完 OCR 仅下载断了：跳过 Cell3，直接合并并重新拉取到本地
    python3 run_ocr.py 预代数_5_8.pdf --download-only

    # 7. 单独关闭保持中的会话释放 GPU
    python3 run_ocr.py --stop
