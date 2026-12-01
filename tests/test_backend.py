"""Regression tests for CUDA wheel selection and reopening installed backends."""
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import setup_backend
from convert import Converter


class BackendTests(unittest.TestCase):
    def test_fp16_cards_keep_their_wheel_with_either_driver_family(self):
        # T4 is sm_75. Pinokio can report an A100 as sm_80 or as RTX 30 class sm_86.
        for target in ("sm_75", "sm_80", "sm_86"):
            for driver in ("550.54.15", "580.65.06"):
                with self.subTest(target=target, driver=driver):
                    self.assertEqual(setup_backend.select_cuda(target, driver), ("fp16", "cu124"))

    def test_fp8_wheel_uses_both_driver_and_architecture(self):
        cases = [
            ("sm_89", "570.124.06", "cu126"),
            ("sm_90", "570.124.06", "cu126"),
            ("sm_89", "580.65.06", "cu130"),
            ("sm_90", "580.65.06", "cu130"),
            ("sm_100", "580.65.06", "cu130"),
            ("sm_120", "580.65.06", "cu130"),
        ]
        for target, driver, wheel in cases:
            with self.subTest(target=target, driver=driver):
                self.assertEqual(setup_backend.select_cuda(target, driver), ("fp8", wheel))

    def test_unsupported_architectures_and_drivers_are_rejected(self):
        cases = [
            ("sm_60", "580.65.06"),
            ("gfx1100", "580.65.06"),
            ("sm_120", "570.124.06"),
            ("sm_89", "510.85.02"),
        ]
        for target, driver in cases:
            with self.subTest(target=target, driver=driver):
                with self.assertRaises(RuntimeError):
                    setup_backend.select_cuda(target, driver)

    def test_unknown_metadata_preserves_the_previous_fp8_attempt(self):
        self.assertEqual(setup_backend.select_cuda("", ""), ("fp8", "cu130"))
        self.assertEqual(setup_backend.select_cuda("sm_89", ""), ("fp8", "cu130"))
        self.assertEqual(setup_backend.select_cuda("sm_75", ""), ("fp16", "cu124"))

    def test_complete_pinokio_metadata_routes_without_running_a_command(self):
        env = {"SVG_GPU": "nvidia", "SVG_GPU_TARGET": "sm_75", "SVG_GPU_DRIVER": "570.124.06"}
        with patch.dict(os.environ, env), patch.object(setup_backend.subprocess, "check_output") as query:
            for system, machine, expected in [
                ("darwin", "arm64", ("mlx", None)),
                ("linux", "x86_64", ("fp16", "cu124")),
                ("win32", "AMD64", ("fp16", "cu124")),
            ]:
                with self.subTest(system=system):
                    with patch.object(sys, "platform", system), patch("platform.machine", return_value=machine):
                        self.assertEqual(setup_backend.select_backend(), expected)
            query.assert_not_called()

    def test_missing_metadata_uses_only_an_unambiguous_nvidia_smi_result(self):
        with patch.object(sys, "platform", "linux"), patch("platform.machine", return_value="x86_64"):
            for target, listing, expected in [
                ("", "7.5, 550.54.15", ("fp16", "cu124")),
                ("sm_89", "7.5, 570.124.06", ("fp8", "cu126")),
                ("", "7.5, 570.124.06\n9.0, 570.124.06", ("fp8", "cu130")),
            ]:
                env = {"SVG_GPU": "nvidia", "SVG_GPU_TARGET": target, "SVG_GPU_DRIVER": ""}
                with self.subTest(target=target, listing=listing), patch.dict(os.environ, env):
                    with patch.object(setup_backend.subprocess, "check_output", return_value=listing):
                        self.assertEqual(setup_backend.select_backend(), expected)

    def test_non_nvidia_linux_machine_is_rejected_before_package_selection(self):
        with patch.object(sys, "platform", "linux"), patch("platform.machine", return_value="x86_64"):
            with patch.dict(os.environ, {"SVG_GPU": "amd"}), self.assertRaisesRegex(RuntimeError, "NVIDIA"):
                setup_backend.select_backend()

    def test_converter_reopens_the_backend_installed_in_the_environment(self):
        with TemporaryDirectory() as prefix, patch.object(sys, "prefix", prefix):
            marker = Path(prefix) / "ready"
            for kind in ("mlx", "fp8", "fp16"):
                with self.subTest(kind=kind):
                    marker.write_text(kind, encoding="utf-8")
                    converter = Converter()
                    self.assertEqual(converter.kind, kind)
                    self.assertEqual(converter.directory, setup_backend.MODELS / kind)

    def test_bad_or_missing_marker_requests_install(self):
        with TemporaryDirectory() as prefix, patch.object(sys, "prefix", prefix):
            with self.assertRaisesRegex(RuntimeError, "Run Install"):
                Converter()
            (Path(prefix) / "ready").write_text("obsolete", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Run Install"):
                Converter()
