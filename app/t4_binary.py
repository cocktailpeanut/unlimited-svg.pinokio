"""Download the Linux Turing CLI and reuse installed CUDA runtime libraries."""
import hashlib
import os
import platform
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = "faisalhr1997/Unlimited-SVG-GGUF-Colab"
REVISION = "7897280dfdb1a55a54de95558ceda3ff5692aea9"
ARCHIVE = "llama-mtmd-cli-cuda.tar.gz"
SHA256 = "d175e1b4a2a8ae37fd150474ae97b44e58ac9f3874b8dba1aa242eabe273b099"

# Published x86-64 Linux wheels containing the SONAMEs this exact ELF needs.
_CUBLAS = "nvidia-cublas==13.0.2.14 --hash=sha256:0cf238ffdbe46c00cb9aa98e7bca745c223a5ca5a53e686ac8b3e5a08fe80d6c"
RUNTIMES = {
    "libcudart.so.13": "nvidia-cuda-runtime==13.0.96 --hash=sha256:7f82250d7782aa23b6cfe765ecc7db554bd3c2870c43f3d1821f1d18aebf0548",
    "libcublas.so.13": _CUBLAS,
    "libcublasLt.so.13": _CUBLAS,
    "libnccl.so.2": "nvidia-nccl-cu13==2.29.7 --hash=sha256:edd81538446786ec3b73972543e53bb43bcaf0bfc8ef76cb679fcc390ffe136d",
}


def eligible(sm, driver):
    if sys.platform != "linux" or platform.machine().lower() not in ("amd64", "x86_64") or sm != 75:
        return False
    driver_version = tuple(int(n) for n in re.findall(r"\d+", driver or ""))
    libc, version = platform.libc_ver()
    # The bundled ggml-cuda library contains native sm_75 images only and uses
    # CUDA 13, GLIBC_2.38 and the host's compatible libstdc++ (checked at load).
    return (driver_version >= (580, 65, 6) and libc == "glibc"
            and tuple(int(n) for n in re.findall(r"\d+", version)) >= (2, 38))


def executable(directory):
    return Path(directory) / REVISION / "bin" / "llama-mtmd-cli"


def environment(directory):
    paths = [str(executable(directory).parent)]
    paths.extend(filter(None, os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)))
    # Colab can expose NVIDIA libraries via the system Python installation,
    # outside the app's venv. Honor those before fetching any runtime wheels.
    sites = [Path(directory) / "runtime", *(Path(p) for p in sys.path if p)]
    for root in (Path("/usr/local/lib"), Path("/usr/lib")):
        sites.extend(root.glob("python*/dist-packages"))
        sites.extend(root.glob("python*/site-packages"))
    for site in sites:
        for subdir in ("nvidia/cu13/lib", "nvidia/nccl/lib"):
            lib = site / subdir
            if lib.is_dir():
                paths.append(str(lib))
    for root in (os.environ.get("CUDA_PATH"), os.environ.get("CUDA_HOME"), "/usr/local/cuda-13", "/usr/local/cuda"):
        if root:
            for subdir in ("targets/x86_64-linux/lib", "lib64"):
                lib = Path(root) / subdir
                if lib.is_dir():
                    paths.append(str(lib))
    return {**os.environ, "LD_LIBRARY_PATH": os.pathsep.join(dict.fromkeys(paths))}


def _unpack(archive, directory):
    destination = directory / REVISION
    with archive.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SHA256:
            raise RuntimeError("The downloaded T4 GGUF binary failed its SHA-256 check.")
        handle.seek(0)
        with TemporaryDirectory(dir=directory) as temp:
            staged = Path(temp) / REVISION
            with tarfile.open(fileobj=handle, mode="r:gz") as bundle:
                bundle.extractall(staged, filter="data")
            if not os.access(staged / "bin" / "llama-mtmd-cli", os.X_OK):
                raise RuntimeError("The T4 binary archive did not contain the expected executable.")
            try:
                staged.rename(destination)
            except OSError:
                if not executable(directory).is_file():
                    raise


def prepare(directory, sm, driver):
    """Install a prebuilt CLI and return the matching CUDA device and free MiB."""
    from setup_backend import download, gguf_device

    if not eligible(sm, driver):
        raise RuntimeError("The prebuilt T4 CLI needs Linux x86-64, sm_75, glibc 2.38+, and NVIDIA driver 580.65.06+.")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if not executable(directory).is_file():
        download(REPO, REVISION, directory, ARCHIVE)
        _unpack(directory / ARCHIVE, directory)
    try:
        return gguf_device(directory, legacy=True)
    except RuntimeError as exc:
        # Only install runtime wheels when the host loader reports a supported
        # missing library. A GPU, driver or host ABI error needs its own diagnostic.
        if not any(name + ": cannot open shared object file" in str(exc) for name in RUNTIMES):
            raise
        env = dict(environment(directory), LC_ALL="C")
        dependencies = subprocess.check_output(["ldd", str(executable(directory))], env=env,
                                               text=True, stderr=subprocess.STDOUT, timeout=30)
        missing = set(re.findall(r"^\s*(\S+) => not found\s*$", dependencies, re.MULTILINE))
        if not missing or missing.difference(RUNTIMES) or re.search(r"version .+ not found", dependencies):
            raise RuntimeError("The T4 CLI needs compatible host libraries.\n" + dependencies) from exc
    packages = sorted({RUNTIMES[name] for name in missing})
    print("Installing missing prebuilt T4 runtime libraries: " + ", ".join(sorted(missing)), flush=True)
    with TemporaryDirectory() as temp:
        requirements = Path(temp) / "runtime.txt"
        requirements.write_text("\n".join(packages) + "\n", encoding="utf-8")
        subprocess.run(["uv", "pip", "install", "--python", sys.executable, "--target", str(directory / "runtime"),
                        "--only-binary", ":all:", "--no-deps", "--require-hashes", "-r", str(requirements)], check=True)
    return gguf_device(directory, legacy=True)
