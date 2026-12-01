"""Earlier GGUF installations must remain launchable without a new build."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import gguf_engine as engine


class CachedEngineTests(unittest.TestCase):
    def test_previous_install_reopens_from_disk(self):
        with TemporaryDirectory() as temp, patch.object(sys, "platform", "linux"):
            directory = Path(temp)
            name = "sm_86-cuda12.8"
            cache = directory / "engine" / engine.REVISION
            cache.mkdir(parents=True)
            (cache / "active").write_text(name)
            self.assertEqual(engine.server_sm(directory), 86)
            self.assertEqual(engine.server_executable(directory), cache / name / "llama-server")
            self.assertIn(str(directory / "engine" / "cuda12.8" / "lib"), engine.server_environment(directory)["LD_LIBRARY_PATH"])
