"""Exercise engine selection and recovery through the installer's public entry point."""
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import gguf_engine as engine


class EngineInstallTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def test_invalid_architecture_or_driver_fails_before_network(self):
        for system, sm, driver, message in (
            ("win32", 120, "566.36", "570"), ("linux", 100, "560.35.03", "570"),
            ("linux", 75, "525.60.11", "525.60.13"), ("win32", 86, "527.01", "528.33"),
            ("linux", 37, "580.00", "sm_37"),
        ):
            with self.subTest(system=system, sm=sm), patch.object(sys, "platform", system), \
                    patch.object(engine, "urlopen") as fetch, self.assertRaisesRegex(engine.EngineBuildError, message):
                with engine.prepared_server(self.directory, sm, driver):
                    self.fail("Preflight admitted an unsupported target")
            fetch.assert_not_called()

    def test_cache_is_scoped_to_architecture_and_preserves_environment(self):
        root = engine._engine(self.directory)
        for sm in (75, 120):
            binary = root / f"sm_{sm}-cuda12.8" / engine._binary()
            binary.parent.mkdir(parents=True)
            binary.touch()
        check = subprocess.CompletedProcess(["llama-server"], 0, stdout="  CUDA1: Selected GPU")
        with patch.object(sys, "platform", "linux"), patch.object(engine, "_source") as fetch, \
                patch.object(engine.subprocess, "run", return_value=check), \
                patch.dict(os.environ, {"LD_LIBRARY_PATH": "/usr/local/lib", "CUDA_VISIBLE_DEVICES": "GPU-test"}):
            for sm in (75, 120):
                with engine.prepared_server(self.directory, sm, "580.82.07"):
                    self.assertEqual(engine.server_sm(self.directory), sm)
                self.assertEqual(engine.server_executable(self.directory).parent.name, f"sm_{sm}-cuda12.8")
                env = engine.server_environment(self.directory)
                self.assertIn("cuda12.8/targets/x86_64-linux/lib", env["LD_LIBRARY_PATH"])
                self.assertTrue(env["LD_LIBRARY_PATH"].endswith("/usr/local/lib"))
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-test")
        fetch.assert_not_called()

    def test_failed_system_build_falls_back_to_managed_and_publishes_verified_binary(self):
        output = self.directory / "built"
        output.write_bytes(b"native binary")
        with patch.object(sys, "platform", "linux"), patch.object(engine, "_source", return_value=self.directory), \
                patch.object(engine, "_system_compiler", return_value=Path("/usr/bin/nvcc")), \
                patch.object(engine, "_managed_tools", return_value=(["conda", "run"], Path("/env/nvcc"), self.directory)) as tools, \
                patch.object(engine, "_build", side_effect=[subprocess.CalledProcessError(1, "cmake"), output]), \
                patch.object(engine, "_check") as validate:
            with engine.prepared_server(self.directory, 103, "580.82"):
                self.assertEqual(engine.server_sm(self.directory), 103)
        self.assertEqual(tools.call_args.args[1], "12.9")
        validate.assert_called_once_with(output, self.directory, False)
        self.assertEqual(engine.server_executable(self.directory).read_bytes(), b"native binary")
        self.assertEqual(engine.server_sm(self.directory), 103)

    def test_failed_update_preserves_the_working_binary_selection(self):
        root = engine._engine(self.directory)
        root.mkdir(parents=True)
        engine._activate(root, "sm_86-system")
        with patch.object(sys, "platform", "linux"), patch.object(engine, "_source", return_value=self.directory), \
                patch.object(engine, "_system_compiler", return_value=None), \
                patch.object(engine, "_managed_tools", return_value=([], Path("/env/nvcc"), self.directory)), \
                patch.object(engine, "_build", return_value=self.directory / "built"), \
                patch.object(engine, "_check", side_effect=engine.EngineBuildError("No CUDA device")), \
                self.assertRaisesRegex(engine.EngineBuildError, "No CUDA device"):
            with engine.prepared_server(self.directory, 89, "580.82"):
                self.fail("Validation should fail")
        self.assertEqual(engine.server_sm(self.directory), 86)
        self.assertFalse((root / "sm_89-cuda12.8").exists())

    def test_failed_model_probe_restores_previous_target_and_preserves_probe_error(self):
        root = engine._engine(self.directory)
        binary = root / "sm_120-system" / engine._binary()
        binary.parent.mkdir(parents=True)
        binary.touch()
        engine._write_text(binary.parent / "cuda-root.txt", self.directory)
        for previous in (None, "sm_75-cuda12.8"):
            if previous:
                engine._activate(root, previous)
            with self.subTest(previous=previous), patch.object(engine, "_check"), \
                    self.assertRaisesRegex(OSError, "model probe"):
                with engine.prepared_server(self.directory, 120, "580.82"):
                    self.assertEqual(engine.server_sm(self.directory), 120)
                    raise OSError("model probe failed")
            if previous:
                self.assertEqual(engine.server_sm(self.directory), 75)
            else:
                self.assertFalse((root / "active").exists())

    def test_archive_checksum_is_checked_before_unpacking(self):
        with patch.object(engine, "urlopen", return_value=io.BytesIO(b"unexpected contents")), \
                self.assertRaisesRegex(engine.EngineBuildError, "SHA-256"):
            engine._source(self.directory)
        self.assertFalse((self.directory / "llama").exists())

    def test_build_requests_uncompressed_native_kernels_for_older_drivers(self):
        with patch.object(engine.subprocess, "run") as run:
            engine._build(self.directory / "source", self.directory / "build", 75,
                          self.directory / "bin/nvcc", [], {})
        configure = run.call_args_list[0].args[0]
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=75-real", configure)
        self.assertIn("-DGGML_CUDA_COMPRESSION_MODE=none", configure)

    def test_windows_library_directory_precedes_inherited_path(self):
        with patch.object(sys, "platform", "win32"), patch.dict(os.environ, {"PATH": "system-tools"}):
            paths = engine._runtime_env(self.directory)["PATH"].split(os.pathsep)
        self.assertEqual(paths, [str(self.directory / "Library/bin"), str(self.directory / "bin"), "system-tools"])

    def test_verified_system_toolkit_survives_clean_start_and_cached_install(self):
        for platform, compiler, key, library in (
            ("win32", "bin/nvcc.exe", "PATH", "bin"),
            ("win32", "bin/x64/nvcc.exe", "PATH", "bin/x64"),
            ("linux", "bin/nvcc", "LD_LIBRARY_PATH", "lib64"),
        ):
            with self.subTest(platform=platform, compiler=compiler), patch.object(sys, "platform", platform):
                directory = self.directory / compiler.replace("/", "-")
                cuda = directory / "CUDA Toolkit"
                output = directory / engine._binary()
                directory.mkdir()
                output.write_bytes(b"system binary")
                check = subprocess.CompletedProcess([], 0, stdout=" CUDA0: GPU")
                with patch.object(engine, "_source", return_value=directory), patch.object(engine, "_msvc_environment"), \
                        patch.object(engine, "_system_compiler", return_value=cuda / compiler), \
                        patch.object(engine, "_build", return_value=output), patch.object(engine.subprocess, "run", return_value=check):
                    with engine.prepared_server(directory, 120, "580.82"):
                        self.assertEqual(engine.server_executable(directory).read_bytes(), b"system binary")
                # Start and a later cached Install have no nvcc, CUDA_PATH or build-shell library paths.
                with patch.dict(os.environ, {key: "startup-path"}, clear=True), \
                        patch.object(engine.shutil, "which", side_effect=AssertionError("Compiler lookup on Start")), \
                        patch.object(engine.subprocess, "run", return_value=check) as probe:
                    expected = str(cuda.resolve() / library)
                    self.assertIn(expected, engine.server_environment(directory)[key].split(os.pathsep))
                    with engine.prepared_server(directory, 120, "580.82"):
                        paths = probe.call_args.kwargs["env"][key].split(os.pathsep)
                        self.assertIn(expected, paths)
                        self.assertEqual(paths[-1], "startup-path")

    def test_existing_system_binary_records_its_compiler_on_first_update(self):
        cuda = self.directory / "legacy-toolkit"
        with patch.object(sys, "platform", "win32"):
            binary = engine._engine(self.directory) / "sm_86-system" / engine._binary()
            binary.parent.mkdir(parents=True)
            binary.touch()
            with patch.object(engine.shutil, "which", return_value=str(cuda / "bin/nvcc.exe")), \
                    patch.object(engine, "_check") as verify, patch.object(engine, "_source") as fetch:
                with engine.prepared_server(self.directory, 86, "580.82"):
                    self.assertEqual(engine.server_executable(self.directory), binary)
                verify.assert_called_once_with(binary.resolve(), cuda.resolve(), True)
                fetch.assert_not_called()
            with patch.dict(os.environ, {"PATH": "clean"}, clear=True), patch.object(engine.shutil, "which", return_value=None):
                self.assertIn(str(cuda.resolve() / "bin"), engine.server_environment(self.directory)["PATH"].split(os.pathsep))
