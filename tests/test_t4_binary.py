"""Verify prebuilt T4 installation, checksum, host gating and runtime reuse."""
import hashlib
import io
import os
import shutil
import sys
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import t4_binary as t4


class T4BinaryTests(unittest.TestCase):
    def test_target_driver_and_glibc_match_the_pinned_binary(self):
        for system, arch, sm, driver, libc, expected in [
            ("linux", "x86_64", 75, "580.82.07", "2.39", True),
            ("linux", "x86_64", 75, "580.65.06", "2.38", True),
            ("linux", "x86_64", 75, "580.65.05", "2.39", False),
            ("linux", "x86_64", 75, "580.82.07", "2.36", False),
            ("linux", "x86_64", 120, "580.82.07", "2.39", False),
            ("linux", "arm64", 75, "580.82.07", "2.39", False),
            ("win32", "AMD64", 75, "580.82.07", "2.39", False),
        ]:
            with self.subTest(system=system, sm=sm, driver=driver, libc=libc), \
                    patch.object(sys, "platform", system), patch("platform.machine", return_value=arch), \
                    patch("platform.libc_ver", return_value=("glibc", libc)):
                self.assertEqual(t4.eligible(sm, driver), expected)

    def test_verified_archive_reopens_without_redownload_or_runtime_install(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "fixture.tgz"
            entry = tarfile.TarInfo("bin/llama-mtmd-cli")
            data = b"prebuilt"
            entry.mode, entry.size = 0o755, len(data)
            with tarfile.open(source, "w:gz") as archive:
                archive.addfile(entry, io.BytesIO(data))
            digest = hashlib.sha256(source.read_bytes()).hexdigest()

            def fetch(repo, revision, directory, filename):
                self.assertEqual((repo, revision, filename), (t4.REPO, t4.REVISION, t4.ARCHIVE))
                shutil.copyfile(source, directory / filename)

            directory = root / "gguf"
            with patch("setup_backend.download", side_effect=fetch) as download, \
                    patch.object(t4, "eligible", return_value=True), patch.object(t4, "SHA256", digest), \
                    patch("setup_backend.gguf_device", return_value=("CUDA1", 14336)) as probe, \
                    patch.object(t4.subprocess, "run") as install:
                for _ in range(2):
                    self.assertEqual(t4.prepare(directory, 75, "580.82.07"), ("CUDA1", 14336))
                self.assertEqual(t4.executable(directory).read_bytes(), data)
                self.assertTrue(os.access(t4.executable(directory), os.X_OK))
                self.assertEqual(download.call_count, 1)
                self.assertEqual(probe.call_count, 2)
                install.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                t4._unpack(source, root)
            self.assertFalse(t4.executable(root).exists())

    def test_installs_only_the_missing_hashed_runtime_wheels_and_rechecks_cuda(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            binary = t4.executable(directory)
            binary.parent.mkdir(parents=True)
            binary.touch()
            failure = RuntimeError("libcublas.so.13: cannot open shared object file")
            deps = "libcublas.so.13 => not found\nlibcublasLt.so.13 => not found\n"

            def install(command, *, check):
                self.assertTrue(check)
                for flag in ("--no-deps", "--require-hashes", "--only-binary", ":all:"):
                    self.assertIn(flag, command)
                self.assertEqual(command[command.index("--target") + 1], str(directory / "runtime"))
                self.assertEqual(Path(command[-1]).read_text().splitlines(), [t4.RUNTIMES["libcublas.so.13"]])

            with patch.object(t4, "eligible", return_value=True), \
                    patch("setup_backend.gguf_device", side_effect=[failure, ("CUDA0", 12000)]) as probe, \
                    patch.object(t4.subprocess, "check_output", return_value=deps), \
                    patch.object(t4.subprocess, "run", side_effect=install) as run:
                self.assertEqual(t4.prepare(directory, 75, "580.82.07"), ("CUDA0", 12000))
                self.assertEqual(run.call_count, 1)
                self.assertEqual(probe.call_count, 2)
            with patch.object(t4, "eligible", return_value=True), \
                    patch("setup_backend.gguf_device", side_effect=failure), \
                    patch.object(t4.subprocess, "check_output", return_value=deps + "libcuda.so.1 => not found\n"), \
                    patch.object(t4.subprocess, "run") as run, self.assertRaisesRegex(RuntimeError, "host libraries"):
                t4.prepare(directory, 75, "580.82.07")
            run.assert_not_called()

    def test_loader_can_find_installed_wheel_and_inherited_runtime_paths(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ, {"LD_LIBRARY_PATH": "/host/gpu"}):
            directory = Path(temp)
            lib = directory / "runtime/nvidia/cu13/lib"
            lib.mkdir(parents=True)
            paths = t4.environment(directory)["LD_LIBRARY_PATH"].split(os.pathsep)
            self.assertEqual(paths[:2], [str(t4.executable(directory).parent), "/host/gpu"])
            self.assertIn(str(lib), paths)
