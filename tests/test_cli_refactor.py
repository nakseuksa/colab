"""Regression and CLI-readiness test suite for refactored Colab scripts."""

import ast
import importlib.util
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent


import types


def load_module(rel_path: str, name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    stubs = {}
    if "torch" not in sys.modules:
        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = type("FakeTensor", (), {})
        fake_torch.LongTensor = fake_torch.Tensor
        fake_torch.FloatTensor = fake_torch.Tensor
        fake_cuda = types.SimpleNamespace(is_available=lambda: False)
        fake_torch.cuda = fake_cuda
        stubs["torch"] = fake_torch
    if "PIL" not in sys.modules:
        fake_pil = types.ModuleType("PIL")
        fake_img = types.ModuleType("PIL.Image")
        fake_img.Image = type("Image", (), {})
        fake_pil.Image = fake_img
        stubs["PIL"] = fake_pil
        stubs["PIL.Image"] = fake_img

    with mock.patch.dict(sys.modules, stubs):
        spec.loader.exec_module(mod)
    return mod


class TestRepoWideCliHygiene(unittest.TestCase):
    def test_all_python_files_parse_cleanly_lf_no_bang_magic(self):
        py_files = sorted(
            p for p in REPO_ROOT.rglob("*.py")
            if ".git" not in p.parts
        )
        self.assertGreaterEqual(len(py_files), 14)
        for p in py_files:
            raw = p.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF detected in {p.relative_to(REPO_ROOT)}")
            src = raw.decode("utf-8")
            ast.parse(src, filename=str(p))
            for lineno, line in enumerate(src.splitlines(), start=1):
                stripped = line.lstrip()
                self.assertFalse(
                    stripped.startswith("!"),
                    f"IPython '!' magic still present in {p.relative_to(REPO_ROOT)}:{lineno}: {stripped}",
                )

    def test_colab_cli_shell_syntax(self):
        script = REPO_ROOT / "colab_cli.sh"
        self.assertTrue(script.exists())
        res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)


class TestMinerU4Fixes(unittest.TestCase):
    def test_dynamic_padding_and_numeric_zip_sorting(self):
        c3 = load_module("minerU4/Cell3.py", "mineru_c3")
        c4 = load_module("minerU4/Cell4.py", "mineru_c4")

        self.assertEqual(c3.format_batch_filename(1, 192, 1280), "pages_0001_0192.zip")
        self.assertEqual(c3.format_batch_filename(1153, 1280, 1280), "pages_1153_1280.zip")

        with tempfile.TemporaryDirectory() as td:
            zdir = Path(td) / "zips"
            mdir = Path(td) / "merged"
            zdir.mkdir()

            # Legacy 3-digit filenames that previously broke lexicographical sort!
            batches = [
                ("pages_001_192.zip", "PART_1"),
                ("pages_193_384.zip", "PART_2"),
                ("pages_1153_1280.zip", "PART_LAST"),
            ]
            for fname, text in batches:
                with zipfile.ZipFile(zdir / fname, "w") as zf:
                    zf.writestr("markdown.md", text)
                    zf.writestr(f"images/{fname}.png", b"PNGDATA")

            out_md = c4.merge_zips(zip_dir=zdir, merged_dir=mdir)
            content = out_md.read_text(encoding="utf-8")
            self.assertEqual(content, "PART_1\n\nPART_2\n\nPART_LAST\n")

    def test_zip_slip_blocked_and_corrupt_zip_rejected(self):
        c3 = load_module("minerU4/Cell3.py", "mineru_c3_b")
        c4 = load_module("minerU4/Cell4.py", "mineru_c4_b")

        with tempfile.TemporaryDirectory() as td:
            corrupt = Path(td) / "bad.zip"
            corrupt.write_bytes(b"not a zip")
            self.assertFalse(c3.is_valid_zip(corrupt))

            evil_zip = Path(td) / "pages_0001_0010.zip"
            with zipfile.ZipFile(evil_zip, "w") as zf:
                zf.writestr("markdown.md", "ok")
                zf.writestr("images/../../escape.txt", "pwned")

            with zipfile.ZipFile(evil_zip, "r") as zf:
                with self.assertRaises(ValueError):
                    c4.safe_extract_image(zf, "images/../../escape.txt", Path(td) / "out")


class TestH100Fixes(unittest.TestCase):
    def test_env_priority_for_secrets(self):
        c2 = load_module("qwen38_27b_h100/cell2.py", "h100_c2")
        c5 = load_module("qwen38_27b_h100/cell5.py", "h100_c5")

        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_from_env", "TS_AUTHKEY": "ts_from_env"}):
            self.assertEqual(c2.read_hf_token(), "hf_from_env")
            self.assertEqual(c5.read_ts_authkey(), "ts_from_env")

    def test_gateway_400_clamping_v0_and_v1_and_small_max_tokens(self):
        c4 = load_module("qwen38_27b_h100/cell4.py", "h100_c4")

        v0_err = "This model's maximum context length is 65536 tokens. However, you requested 70000 tokens (55000 in the messages, 15000 in the completion)."
        v1_err = "This model's maximum context length is 65536 tokens. You passed 60000 input tokens and requested 16384 output tokens."
        self.assertEqual(c4.compute_clamped_max_tokens_from_400(v0_err, 15000), 65536 - 55000 - 64)
        self.assertEqual(c4.compute_clamped_max_tokens_from_400(v1_err, 16384), 65536 - 60000 - 64)

        small_req = c4.normalize_chat_request_payload({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64})
        self.assertEqual(small_req["max_tokens"], 64)

        default_req = c4.normalize_chat_request_payload({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(default_req["max_tokens"], 16384)


class TestG4SchedulerAndSecurityFixes(unittest.TestCase):
    def test_scheduler_isolates_rope_deltas_when_second_session_joins(self):
        c4 = load_module("qwen38_27b/cell4.py", "q38_c4")

        class DummyModel:
            def __init__(self):
                self.rope_deltas = None

        sched = c4.G4FairStepScheduler()
        m = DummyModel()
        observed = {}

        # Thread 1 runs step 1 ALONE (active_sessions == 1), sets rope_deltas = "S1"
        t1_step1_done = threading.Event()
        t2_done = threading.Event()

        def worker1():
            sched.inc_session()
            sched.reset_thread_state()
            with sched.step(m):
                m.rope_deltas = "S1"
            t1_step1_done.set()
            t2_done.wait(timeout=5)
            with sched.step(m):
                observed["t1_step2"] = m.rope_deltas
            sched.dec_session()

        def worker2():
            t1_step1_done.wait(timeout=5)
            sched.inc_session()
            sched.reset_thread_state()
            with sched.step(m):
                observed["t2_step1_initial"] = m.rope_deltas
                m.rope_deltas = "S2"
            sched.dec_session()
            t2_done.set()

        t1 = threading.Thread(target=worker1)
        t2 = threading.Thread(target=worker2)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)

        self.assertIsNone(observed["t2_step1_initial"])
        self.assertEqual(observed["t1_step2"], "S1")

    def test_parse_output_and_ssrf_guard(self):
        c4 = load_module("qwen38_27b/cell4.py", "q38_c4_sec")
        _, content, tcs = c4.parse_qwen_output(
            "示例：<tool_call>{\"name\":\"foo\"}</tool_call>",
            prompt_opened_think=False,
            parse_tools=False,
        )
        self.assertEqual(tcs, [])
        self.assertIn("<tool_call>", content)

        with self.assertRaises(ValueError):
            c4._validate_remote_image_url("http://127.0.0.1:8000/v1/models")


if __name__ == "__main__":
    unittest.main()
