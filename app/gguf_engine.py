"""Open resident GGUF engines created by earlier launcher versions."""
import os
import re
import shutil
import sys
from pathlib import Path


REVISION = "3c21395dea93d2659d92e261558f7827ee690854"


def _engine(directory):
    return Path(directory) / "engine" / REVISION


def _binary():
    return "llama-server.exe" if sys.platform == "win32" else "llama-server"


def _selected(directory):
    try:
        selected = (_engine(directory) / "active").read_text().strip()
        if re.fullmatch(r"sm_\d+-(system(?:-[0-9a-f]{16})?|cuda12\.[89])", selected):
            return selected
    except FileNotFoundError:
        pass
    raise RuntimeError("Run Install in Pinokio to prepare the CUDA GGUF engine.")


def server_executable(directory):
    return _engine(directory) / _selected(directory) / _binary()


def server_sm(directory):
    return int(_selected(directory).split("-", 1)[0][3:])


def _cuda_root(nvcc):
    binary_dir = Path(nvcc).resolve().parent
    if binary_dir.name.lower() == "x64" and binary_dir.parent.name.lower() == "bin":
        binary_dir = binary_dir.parent
    return binary_dir.parent


def _system_root(binary):
    marker = binary.parent / "cuda-root.txt"
    if marker.is_file():
        root = Path(marker.read_text(encoding="utf-8").strip())
        if root.is_absolute():
            return root
    # Cache migration for system binaries created before the toolkit was recorded.
    nvcc = shutil.which("nvcc")
    if nvcc:
        return _cuda_root(nvcc)
    for key in ("CUDA_PATH", "CUDA_HOME"):
        if os.environ.get(key) and Path(os.environ[key]).is_absolute():
            return Path(os.environ[key]).resolve()
    return None


def _runtime_env(prefix, system=False):
    env = os.environ.copy()
    if prefix is None:
        return env
    if system and sys.platform == "win32":
        key, paths = "PATH", [prefix / "bin/x64", prefix / "bin"]
    elif system:
        key = "LD_LIBRARY_PATH"
        paths = [prefix / "lib64", prefix / "targets/x86_64-linux/lib", prefix / "lib",
                 prefix / "lib/x86_64-linux-gnu"]
    elif sys.platform == "win32":
        key, paths = "PATH", [prefix / "Library/bin", prefix / "bin"]
    else:
        key, paths = "LD_LIBRARY_PATH", [prefix / "lib", prefix / "targets/x86_64-linux/lib"]
    env[key] = os.pathsep.join([*(str(path) for path in paths), env.get(key, "")]).rstrip(os.pathsep)
    return env


def server_environment(directory):
    selected = _selected(directory)
    toolkit = selected.split("-", 1)[1]
    if toolkit.startswith("system"):
        return _runtime_env(_system_root(_engine(directory) / selected / _binary()), system=True)
    return _runtime_env(Path(directory) / "engine" / toolkit)
