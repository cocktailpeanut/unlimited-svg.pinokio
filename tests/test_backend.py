"""Backend selection, model migration, and verification before marking an install ready."""
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import setup_backend as setup
from convert import Converter


class BackendTests(unittest.TestCase):
    def test_pinokio_targets_use_gguf_on_both_nvidia_platforms(self):
        for system, machine in (("linux", "x86_64"), ("win32", "AMD64")):
            for sm in (75, 80, 86, 89, 90, 100, 120):
                with self.subTest(system=system, sm=sm), patch.object(sys, "platform", system), \
                        patch("platform.machine", return_value=machine), patch.object(setup.subprocess, "check_output", return_value=""):
                    with patch.dict(os.environ, {"SVG_GPU": "nvidia", "SVG_GPU_TARGET": f"sm_{sm}",
                                                 "SVG_GPU_DRIVER": "580.82.07"}, clear=True):
                        self.assertEqual(setup.select_backend(), ("gguf", sm, "580.82.07"))

    def test_mlx_and_unsupported_platforms(self):
        with patch.object(sys, "platform", "darwin"), patch("platform.machine", return_value="arm64"):
            self.assertEqual(setup.select_backend(), ("mlx", None, None))
        for system, machine, gpu in (("darwin", "x86_64", ""), ("linux", "aarch64", "nvidia"),
                                     ("win32", "AMD64", "amd")):
            with self.subTest(system=system), patch.object(sys, "platform", system), \
                    patch("platform.machine", return_value=machine), patch.dict(os.environ, {"SVG_GPU": gpu}):
                with self.assertRaisesRegex(RuntimeError, "NVIDIA"):
                    setup.select_backend()

    def test_missing_pinokio_metadata(self):
        for target, listing, sm in [
            ("", "7.5, 550.54.15", 75),
            ("sm_86", "8.0, 550.54.15", 80),
            ("", "8.6, 550.54.15\n8.6, 550.54.15", 86),
            ("", "", None),
        ]:
            with self.subTest(target=target, listing=listing), patch.object(sys, "platform", "linux"), \
                    patch("platform.machine", return_value="x86_64"), \
                    patch.dict(os.environ, {"SVG_GPU_TARGET": target}, clear=True), \
                    patch.object(setup.subprocess, "check_output", return_value=listing):
                if sm is None:
                    with self.assertRaisesRegex(RuntimeError, "architecture and driver"):
                        setup.select_backend()
                else:
                    self.assertEqual(setup.select_backend(), ("gguf", sm, "550.54.15"))

    def test_mixed_gpu_compiler_target_follows_cuda_visibility(self):
        listing = "8.9, 580.82.07\n12.0, 580.82.07"
        for mask, target, visible, sm in (
            ("1", "sm_89", ["sm_120"], 120),
            ("1,0", "sm_89", ["sm_120", "sm_89"], 89),
            ("1,0", "", ["sm_120", "sm_89"], 120),
            (None, "sm_120", ["sm_89", "sm_120"], 120),
        ):
            env = {"SVG_GPU_TARGET": target}
            if mask is not None:
                env["CUDA_VISIBLE_DEVICES"] = mask
            with self.subTest(mask=mask, target=target), patch.object(sys, "platform", "linux"), \
                    patch("platform.machine", return_value="x86_64"), patch.dict(os.environ, env, clear=True), \
                    patch.object(setup.subprocess, "check_output", return_value=listing) as query, \
                    patch.object(setup, "cuda_visible_targets", return_value=visible) as enumerate_cuda:
                self.assertEqual(setup.select_backend(), ("gguf", sm, "580.82.07"))
                enumerate_cuda.assert_called_once()
                self.assertNotIn("--id", query.call_args.args[0])

    def test_single_uuid_queries_only_the_selected_physical_device(self):
        with patch.object(sys, "platform", "linux"), patch("platform.machine", return_value="x86_64"), \
                patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-abcd"}, clear=True), \
                patch.object(setup.subprocess, "check_output", return_value="12.0, 580.82.07") as query, \
                patch.object(setup, "cuda_visible_targets") as enumerate_cuda:
            self.assertEqual(setup.select_backend(), ("gguf", 120, "580.82.07"))
            self.assertEqual(query.call_args.args[0][-2:], ["--id", "GPU-abcd"])
            enumerate_cuda.assert_not_called()

    def test_explicitly_disabled_cuda_stops_before_hardware_probes(self):
        for visible in ("", "-1"):
            with self.subTest(visible=visible), patch.object(sys, "platform", "win32"), \
                    patch("platform.machine", return_value="AMD64"), \
                    patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": visible}, clear=True), \
                    patch.object(setup.subprocess, "check_output") as query, \
                    self.assertRaisesRegex(RuntimeError, "CUDA_VISIBLE_DEVICES hides all"):
                setup.select_backend()
            query.assert_not_called()

    def test_resident_selection_reads_memory_of_matching_visible_device(self):
        devices = "  Device 0: RTX 5080, compute capability 12.0, VMM: yes\n  Device 1: Tesla T4, compute capability 7.5, VMM: yes\nAvailable devices:\n  CUDA0: RTX 5080 (16303 MiB, 13912 MiB free)\n"
        devices += "  CUDA1: Tesla T4 (14912 MiB, 4300 MiB free)\n"
        with patch("gguf_engine.server_sm", return_value=75) as compiled_sm, patch("gguf_engine.server_executable", return_value=Path("llama-server")), \
                patch("gguf_engine.server_environment", return_value={}), \
                patch.object(setup.subprocess, "check_output", return_value=devices) as run:
            self.assertEqual(setup.gguf_device(Path("/tmp/example")), ("CUDA1", 4300))
            compiled_sm.return_value = 120
            self.assertEqual(setup.gguf_device(Path("/tmp/example")), ("CUDA0", 13912))
            self.assertIn("--list-devices", run.call_args.args[0])
            run.return_value = "Available devices:\n"
            with self.assertRaisesRegex(RuntimeError, "sm_120"):
                setup.gguf_device(Path("/tmp/example"))
            run.side_effect = subprocess.CalledProcessError(1, "llama-server", output="CUDA driver mismatch")
            with self.assertRaisesRegex(RuntimeError, "CUDA driver mismatch"):
                setup.gguf_device(Path("/tmp/example"))

    def test_gguf_quantization_and_projector_revision(self):
        for sm, free, model in ((75, 14912, setup.GGUF_Q5), (89, 5700, setup.GGUF_Q4),
                                (120, 7167, setup.GGUF_Q4), (86, 7600, setup.GGUF_Q5),
                                (89, 9215, setup.GGUF_Q5), (80, 40536, setup.GGUF_Q8),
                                (120, 9216, setup.GGUF_Q8), (120, 15800, setup.GGUF_Q8)):
            with self.subTest(sm=sm, free=free), TemporaryDirectory() as temp, \
                    patch("gguf_engine.prepared_server") as build, patch.object(setup, "gguf_device", return_value=("CUDA0", free)), \
                    patch.object(setup, "install") as install, patch.object(setup, "download") as download, \
                    patch("gguf_runner.GGUFRunner") as runner:
                directory = Path(temp)
                setup.prepare_gguf(directory, sm, "580.82.07")
                build.assert_called_once_with(directory, sm, "580.82.07")
                install.assert_called_once_with("pillow==13.0.0")
                expected = (setup.GGUF_REPO, setup.GGUF_REVISION) if model != setup.GGUF_Q5 else (
                    setup.GGUF_Q5_REPO, setup.GGUF_Q5_REVISION)
                self.assertEqual(download.call_args_list, [
                    call(setup.GGUF_REPO, setup.GGUF_REVISION, (directory / setup.GGUF_SERVER_PROJECTOR).parent,
                         setup.GGUF_PROJECTOR),
                    call(*expected, directory, model),
                ])
                runner.assert_called_once_with(directory, model_name=model)
                runner.return_value.probe.assert_called_once()
                runner.return_value.close.assert_called_once()
                self.assertEqual(setup.gguf_model_name(directory), model)

    def test_an_out_of_memory_probe_retries_q5(self):
        with TemporaryDirectory() as temp, patch("gguf_engine.prepared_server"), \
                patch.object(setup, "gguf_device", return_value=("CUDA0", 12288)), patch.object(setup, "install"), \
                patch.object(setup, "download"), patch("gguf_runner.GGUFRunner") as runner:
            directory = Path(temp)
            runner.return_value.probe.side_effect = [RuntimeError("CUDA out of memory"), None]
            setup.prepare_gguf(directory, 120, "580.82.07")
            self.assertEqual([c.kwargs["model_name"] for c in runner.call_args_list], [setup.GGUF_Q8, setup.GGUF_Q5])
            self.assertEqual(runner.return_value.close.call_count, 2)
            self.assertEqual(setup.gguf_model_name(directory), setup.GGUF_Q5)

    def test_failed_migration_preserves_previously_working_backend_and_model(self):
        with TemporaryDirectory() as temp, patch.object(sys, "prefix", temp), \
                patch.object(setup, "select_backend", return_value=("gguf", 120, "580.82.07")), \
                patch.object(setup, "MODELS", Path(temp)), patch("gguf_engine.prepared_server"), \
                patch.object(setup, "gguf_device", return_value=("CUDA0", 12288)), patch.object(setup, "install"), \
                patch.object(setup, "download"), patch("gguf_runner.GGUFRunner") as runner:
            (Path(temp) / "ready").write_text("fp8")
            directory = Path(temp) / "gguf"
            directory.mkdir()
            (directory / "model.txt").write_text(setup.GGUF_Q5)
            runner.return_value.probe.side_effect = RuntimeError("CUDA kernel mismatch")
            with self.assertRaisesRegex(RuntimeError, "kernel mismatch"):
                setup.setup()
            self.assertEqual(setup.backend(), "fp8")
            self.assertEqual(setup.gguf_model_name(directory), setup.GGUF_Q5)
            runner.return_value.close.assert_called_once()
            runner.return_value.probe.side_effect = None
            setup.setup()
            self.assertEqual(setup.backend(), "gguf")
            self.assertEqual(setup.gguf_model_name(directory), setup.GGUF_Q8)

    def test_converter_reopens_previously_installed_backends(self):
        with TemporaryDirectory() as temp, patch.object(sys, "prefix", temp):
            marker = Path(temp) / "ready"
            for kind in ("mlx", "fp8", "fp16", "gguf"):
                marker.write_text(kind)
                converter = Converter()
                self.assertEqual(converter.kind, kind)
                self.assertEqual(converter.directory, setup.MODELS / kind)
            for kind in ("obsolete", ""):
                marker.write_text(kind)
                with self.assertRaisesRegex(RuntimeError, "Run Install"):
                    Converter()
