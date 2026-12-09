"""Tests for Google Drive directory scanning and batch OCR expansion in minerU4/run_ocr.py."""

import contextlib
import importlib.util
import io
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_run_ocr():
    path = REPO_ROOT / "minerU4" / "run_ocr.py"
    spec = importlib.util.spec_from_file_location("mineru_run_ocr", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mineru_run_ocr"] = mod
    spec.loader.exec_module(mod)
    return mod


class FakeLocalExecRunner:
    """Executes the remote Python inspection snippet locally against a temp directory."""

    def __init__(self, *, dry_run: bool = False):
        self.dry_run = dry_run
        self.session = "mineru"
        self.gpu = "L4"
        self.requested_gpu = "L4"
        self.session_active = True
        self.gpu_attempts = []
        self.exec_disconnect_retries = []
        self.exec_code_calls = []

    def exec_code(self, code: str, *, stage: str = "EXEC", **kwargs):
        self.exec_code_calls.append((stage, code))
        buf = io.StringIO()
        ns = {"__name__": "__main__"}
        with contextlib.redirect_stdout(buf):
            exec(compile(code, f"<remote:{stage}>", "exec"), ns, ns)
        return subprocess.CompletedProcess(["colab", "exec"], 0, buf.getvalue(), "")


class TestRunOcrDirectorySupport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_run_ocr()

    def _make_logger(self, td: str):
        return self.mod.RunLogger(Path(td), "mineru", "test", enabled=False)

    def test_natural_sort_key(self):
        names = ["革命10.pdf", "革命2.pdf", "革命1.pdf", "01.pdf", "1.pdf", "alpha.PDF"]
        sorted_names = sorted(names, key=self.mod.natural_sort_key)
        self.assertEqual(
            sorted_names,
            ["01.pdf", "1.pdf", "alpha.PDF", "革命1.pdf", "革命2.pdf", "革命10.pdf"],
        )

    def test_directory_scans_only_current_dir_non_recursively_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as td:
            drive_mount = td
            drive_root = str(Path(td) / "MyDrive")
            books_dir = Path(drive_root) / "books"
            nested_dir = books_dir / "nested"
            nested_dir.mkdir(parents=True)

            # Current directory files
            (books_dir / "革命10.pdf").write_bytes(b"%PDF-10")
            (books_dir / "革命2.pdf").write_bytes(b"%PDF-2")
            (books_dir / "革命1.PDF").write_bytes(b"%PDF-1")
            (books_dir / "._hidden.pdf").write_bytes(b"macos junk")
            (books_dir / "notes.txt").write_text("not a pdf", encoding="utf-8")
            # Nested directory PDF must NOT be included
            (nested_dir / "inside_subdir.pdf").write_bytes(b"%PDF-nested")

            runner = FakeLocalExecRunner()
            logger = self._make_logger(td)

            resolved = self.mod.resolve_and_verify_remote_inputs(
                runner,
                logger,
                ["books/", "books/革命2.pdf"],
                drive_mount=drive_mount,
                drive_root=drive_root,
                download_only=False,
            )

            self.assertEqual(
                resolved,
                [
                    str(books_dir / "革命1.PDF"),
                    str(books_dir / "革命2.pdf"),
                    str(books_dir / "革命10.pdf"),
                ],
            )

    def test_empty_directory_with_only_nested_pdfs_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as td:
            drive_mount = td
            drive_root = str(Path(td) / "MyDrive")
            parent_dir = Path(drive_root) / "parent"
            sub_dir = parent_dir / "sub1"
            sub_dir.mkdir(parents=True)
            (sub_dir / "only_in_sub.pdf").write_bytes(b"%PDF-sub")

            runner = FakeLocalExecRunner()
            logger = self._make_logger(td)

            with self.assertRaises(self.mod.PipelineError) as ctx:
                self.mod.resolve_and_verify_remote_inputs(
                    runner,
                    logger,
                    ["parent"],
                    drive_mount=drive_mount,
                    drive_root=drive_root,
                    download_only=False,
                )

            err = str(ctx.exception)
            self.assertIn("仅扫描当前目录", err)
            self.assertIn("sub1", err)

    def test_download_only_expands_directory_and_allows_missing_single_file(self):
        with tempfile.TemporaryDirectory() as td:
            drive_mount = td
            drive_root = str(Path(td) / "MyDrive")
            books_dir = Path(drive_root) / "books"
            books_dir.mkdir(parents=True)
            (books_dir / "a.pdf").write_bytes(b"%PDF-a")
            (books_dir / "b.pdf").write_bytes(b"%PDF-b")

            runner = FakeLocalExecRunner()
            logger = self._make_logger(td)

            resolved = self.mod.resolve_and_verify_remote_inputs(
                runner,
                logger,
                ["books", "already_deleted.pdf"],
                drive_mount=drive_mount,
                drive_root=drive_root,
                download_only=True,
            )

            self.assertEqual(
                resolved,
                [
                    str(books_dir / "a.pdf"),
                    str(books_dir / "b.pdf"),
                    str(Path(drive_root) / "already_deleted.pdf"),
                ],
            )

    def test_main_runs_each_pdf_in_directory_and_fails_fast_before_setup_on_empty_dir(self):
        with tempfile.TemporaryDirectory() as td:
            drive_mount = td
            drive_root = Path(td) / "MyDrive"
            books_dir = drive_root / "books"
            empty_dir = drive_root / "empty_books"
            nested_dir = books_dir / "sub"
            nested_dir.mkdir(parents=True)
            empty_dir.mkdir(parents=True)
            local_out = Path(td) / "out"

            (books_dir / "doc2.pdf").write_bytes(b"%PDF-2")
            (books_dir / "doc10.pdf").write_bytes(b"%PDF-10")
            (books_dir / "doc1.pdf").write_bytes(b"%PDF-1")
            (nested_dir / "ignored.pdf").write_bytes(b"%PDF-nested")

            executed_files = []

            class MockColabRunner(FakeLocalExecRunner):
                def __init__(self, *args, **kwargs):
                    super().__init__(dry_run=kwargs.get("dry_run", False))

                def verify_cli_available(self):
                    return None

                def probe_session(self, drive_mount_arg, local_models_dir, env_state_file):
                    return {
                        "drive_mounted": True,
                        "mineru_installed": False,
                        "models_ready": False,
                        "env_state_ready": False,
                        "gpu": "L4",
                    }

                def exec_file(self, script_path: Path, *, stage: str, timeout: int = 0, env_vars=None, **kwargs):
                    executed_files.append((stage, script_path.name, dict(env_vars or {})))

                def exec_code(self, code: str, *, stage: str = "EXEC", **kwargs):
                    if stage == "PACK":
                        return subprocess.CompletedProcess(
                            ["colab", "exec"],
                            0,
                            self.mod_bundle_line(),
                            "",
                        )
                    if stage == "CLEANUP":
                        return subprocess.CompletedProcess(["colab", "exec"], 0, "", "")
                    return super().exec_code(code, stage=stage, **kwargs)

                def mod_bundle_line(self):
                    return (
                        f'{TestRunOcrDirectorySupport.mod.BUNDLE_MARKER}'
                        '{"zip_path":"/tmp/x.zip","file_count":1,"size_bytes":10,"image_count":0,"has_md":true}\n'
                    )

                def download(self, remote_path: str, local_path: Path):
                    local_path.parent.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(local_path, "w") as zf:
                        zf.writestr("full_book.md", f"# {Path(remote_path).stem}\n")

                def stop_session(self):
                    self.session_active = False

            # 1) Empty directory should fail fast BEFORE Cell1 / Cell2
            with mock.patch.object(self.mod, "ColabRunner", MockColabRunner):
                rc = self.mod.main(
                    [
                        "empty_books",
                        "--drive-mount",
                        drive_mount,
                        "--drive-root",
                        str(drive_root),
                        "--local-out",
                        str(local_out),
                        "--no-log",
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertEqual(executed_files, [])

            # 2) Valid directory should run Cell1 & Cell2 once, then Cell3 & Cell4 for each PDF in natural order
            with mock.patch.object(self.mod, "ColabRunner", MockColabRunner):
                rc = self.mod.main(
                    [
                        "books",
                        "--drive-mount",
                        drive_mount,
                        "--drive-root",
                        str(drive_root),
                        "--local-out",
                        str(local_out),
                        "--no-log",
                    ]
                )
            self.assertEqual(rc, 0)

            cell1_calls = [e for e in executed_files if e[0] == "CELL1"]
            cell2_calls = [e for e in executed_files if e[0] == "CELL2"]
            cell3_pdfs = [Path(e[2]["PDF_PATH"]).name for e in executed_files if e[0] == "CELL3"]
            self.assertEqual(len(cell1_calls), 1)
            self.assertEqual(len(cell2_calls), 1)
            self.assertEqual(cell3_pdfs, ["doc1.pdf", "doc2.pdf", "doc10.pdf"])
            for stem in ("doc1", "doc2", "doc10"):
                self.assertTrue((local_out / stem / "full_book.md").is_file())
            self.assertFalse((local_out / "ignored").exists())

            # 3) Multi-PDF directory with --name or --total-pages should fail before Cell1/Cell2
            executed_files.clear()
            with mock.patch.object(self.mod, "ColabRunner", MockColabRunner):
                rc_name = self.mod.main(
                    [
                        "books",
                        "--name",
                        "single_only",
                        "--drive-mount",
                        drive_mount,
                        "--drive-root",
                        str(drive_root),
                        "--local-out",
                        str(local_out),
                        "--no-log",
                    ]
                )
                rc_pages = self.mod.main(
                    [
                        "books",
                        "--total-pages",
                        "50",
                        "--drive-mount",
                        drive_mount,
                        "--drive-root",
                        str(drive_root),
                        "--local-out",
                        str(local_out),
                        "--no-log",
                    ]
                )
            self.assertEqual(rc_name, 1)
            self.assertEqual(rc_pages, 1)
            self.assertEqual(executed_files, [])

    def test_interactive_ls_all_selection(self):
        with tempfile.TemporaryDirectory() as td:
            runner = FakeLocalExecRunner()
            logger = self._make_logger(td)
            fake_pdfs = [
                {"path": "/content/drive/MyDrive/books/a.pdf", "rel": "a.pdf", "size": 100},
                {"path": "/content/drive/MyDrive/books/b.pdf", "rel": "b.pdf", "size": 200},
            ]
            with (
                mock.patch.object(self.mod, "ensure_environment_ready"),
                mock.patch.object(self.mod, "list_drive_pdfs", return_value=fake_pdfs),
                mock.patch("builtins.input", side_effect=["ls books", "all"]),
            ):
                selected = self.mod.prompt_interactive_inputs(
                    runner,
                    logger,
                    drive_mount="/content/drive",
                    drive_root="/content/drive/MyDrive",
                    drive_models_dir="/content/drive/MyDrive/mineru_home/models",
                    local_models_dir="/content/mineru_models",
                    env_state_file="/content/mineru_env.json",
                    disable_cudnn=True,
                    force_setup=False,
                )
            self.assertEqual(
                selected,
                [
                    "/content/drive/MyDrive/books/a.pdf",
                    "/content/drive/MyDrive/books/b.pdf",
                ],
            )


if __name__ == "__main__":
    unittest.main()
