"""Install the CUDA llama-server with Unlimited-SVG's untiled 2048px vision support."""
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen


REVISION = "3c21395dea93d2659d92e261558f7827ee690854"
SOURCE = "https://codeload.github.com/NairoDorian/llama.cpp/tar.gz/" + REVISION
SOURCE_SHA256 = "b2c6dac2003695ac825ae5464549d679e19460bffbf030918a626b17a87a3a97"
# The fork's CUDA release builds use CCCL v3.4.3.
CCCL = "https://codeload.github.com/NVIDIA/cccl/tar.gz/5fb1013e3c6f72877a2ebd30f54fe5158d64eec4"
CCCL_SHA256 = "a87760bed120043b2cb58ee0482e13bb246cf77ec14b49542fb8688842bd91b5"
# NVIDIA's --list-gpu-code output for the pinned 12.8 and 12.9 compilers.
CUDA_12_8_TARGETS = {50, 52, 53, 60, 61, 62, 70, 72, 75, 80, 86, 87, 89, 90, 100, 101, 120}


class EngineBuildError(RuntimeError):
    pass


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
    raise EngineBuildError("Run Install in Pinokio to prepare the CUDA GGUF engine.")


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


def _unpack(url, checksum, destination):
    archive = destination.with_suffix(".tar.gz")
    with urlopen(url, timeout=90) as source, archive.open("wb") as dest:
        shutil.copyfileobj(source, dest)
    with archive.open("rb") as downloaded:
        if hashlib.file_digest(downloaded, "sha256").hexdigest() != checksum:
            raise EngineBuildError(f"The {destination.name} source failed its SHA-256 check. Retry Install.")
    # Drop GitHub's long archive prefix to fit compiler paths on Windows. Neither
    # project's build inputs contain links (CCCL links two contributor files).
    def member_filter(member, path):
        name = member.name.partition("/")[2]
        if name and (member.isfile() or member.isdir()):
            return tarfile.data_filter(member.replace(name=name), path)

    destination.mkdir()
    with tarfile.open(archive, "r:gz") as source:
        source.extractall(destination, filter=member_filter)


def _source(scratch):
    source = scratch / "llama"
    _unpack(SOURCE, SOURCE_SHA256, source)
    _unpack(CCCL, CCCL_SHA256, scratch / "cccl")
    return source


def _msvc_environment():
    env = os.environ.copy()
    if sys.platform != "win32" or (shutil.which("cl") and env.get("INCLUDE") and env.get("LIB")):
        return env
    locator = Path(env.get("ProgramFiles(x86)", "")) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if locator.is_file():
        install = subprocess.check_output([
            str(locator), "-latest", "-products", "*", "-version", "[16.0,18.0)",
            "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath",
        ], text=True).strip()
        script = Path(install) / "VC/Auxiliary/Build/vcvars64.bat"
        if install and script.is_file():
            # Keep path and quoting out of cmd's command text.
            env["USVG_VCVARS"] = str(script)
            variables = subprocess.check_output('cmd.exe /d /u /c call "%USVG_VCVARS%" >nul && set', env=env)
            return dict(line.split("=", 1) for line in variables.decode("utf-16-le").splitlines()
                        if "=" in line and not line.startswith("="))
    raise EngineBuildError("CUDA compilation requires the Visual Studio C++ Build Tools. "
                           "Install the Windows build tools from Pinokio's dependencies screen and retry Install.")


def _system_compiler(sm):
    nvcc = shutil.which("nvcc")
    if nvcc and shutil.which("ninja") and shutil.which("cmake"):
        try:
            targets = subprocess.check_output([nvcc, "--list-gpu-code"], text=True, timeout=15)
            if f"sm_{sm}" in targets.split():
                return Path(nvcc)
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def _managed_tools(directory, version, env):
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if not conda:
        raise EngineBuildError("The CUDA build needs Pinokio's Conda or an installed CUDA Toolkit, CMake and Ninja.")
    prefix = Path(directory) / "engine" / ("cuda" + version)
    win = sys.platform == "win32"
    platform = "win-64" if win else "linux-64"
    # Use the native compiler package directly. The Windows cuda-nvcc metapackage
    # pulls in VS2017 activation scripts that override Pinokio's active MSVC.
    nvcc_version, label = ("12.8.93", "12.8.1") if version == "12.8" else ("12.9.86", "12.9.1")
    packages = [f"cuda-nvcc_{platform}={nvcc_version}", f"cuda-cudart-dev={version}",
                f"libcublas-dev={version}", "cmake=4.1", "ninja=1.13"]
    if not win:
        packages.append("gxx_linux-64=13")
    action = "install" if (prefix / "conda-meta/history").is_file() else "create"
    subprocess.run([conda, action, "--yes", "--prefix", str(prefix), "--override-channels",
                    "-c", "nvidia/label/cuda-" + label, "-c", "conda-forge", *packages], check=True, env=env)
    nvcc = prefix / ("Library/bin/nvcc.exe" if win else "bin/nvcc")
    if not nvcc.is_file():
        raise EngineBuildError(f"The CUDA {version} compiler is missing from {prefix}. Retry Install.")
    return [conda, "run", "--no-capture-output", "--prefix", str(prefix)], nvcc, prefix


@contextmanager
def _install_lock(directory):
    # Install and Update can run in separate processes. In particular Conda must
    # never have two writers to a prefix while a compiler is using its libraries.
    with (directory / "install.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except PermissionError:
                    time.sleep(1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _build(source, build, sm, nvcc, commands, env):
    # Uncompressed native kernels also load on drivers predating CUDA 12.4.
    subprocess.run([*commands, "cmake", "-S", str(source), "-B", str(build), "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=OFF", "-DGGML_NATIVE=OFF",
                    "-DGGML_CUDA=ON", "-DGGML_CUDA_NCCL=OFF", "-DGGML_CUDA_COMPRESSION_MODE=none",
                    "-DGGML_CUDA_CCCL_VERSION=v3.4.3",
                    f"-DFETCHCONTENT_SOURCE_DIR_CCCL={source.parent / 'cccl'}",
                    f"-DCMAKE_CUDA_ARCHITECTURES={sm}-real", f"-DCMAKE_CUDA_COMPILER={nvcc}",
                    f"-DCUDAToolkit_ROOT={_cuda_root(nvcc)}", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF",
                    "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
                    "-DLLAMA_BUILD_APP=OFF"], check=True, env=env)
    subprocess.run([*commands, "cmake", "--build", str(build), "--parallel", str(min(4, os.cpu_count() or 1)),
                    "--target", "llama-server"], check=True, env=env)
    return build / "bin" / _binary()


def _check(binary, prefix, system=False):
    check = subprocess.run([str(binary), "--list-devices"], text=True, errors="replace", stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, env=_runtime_env(prefix, system), timeout=60)
    if check.returncode or not re.search(r"^\s*CUDA\d+:", check.stdout, re.MULTILINE):
        raise EngineBuildError(f"llama-server could not load CUDA (exit {check.returncode}).\n" + check.stdout[-1500:])


def _write_text(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as file:
        file.write(str(value) + "\n")
    try:
        os.replace(file.name, path)
    finally:
        Path(file.name).unlink(missing_ok=True)


def _activate(engine, selected):
    _write_text(engine / "active", selected)


@contextmanager
def prepared_server(directory, sm, driver):
    """Select an engine for model validation, committing the selection on success."""
    directory = Path(directory).resolve()
    # CUDA 12 supports minor-version compatibility when shipping native device code.
    minimum = (528, 33) if sys.platform == "win32" else (525, 60, 13)
    if sm >= 100:
        minimum = (570,)
    version = tuple(map(int, re.findall(r"\d+", driver)))
    if version < minimum:
        required = ".".join(map(str, minimum))
        raise EngineBuildError(f"sm_{sm} needs NVIDIA driver {required} or newer. "
                               f"Update driver {driver} and retry Install.")
    if sm not in CUDA_12_8_TARGETS and sm not in (103, 121):
        raise EngineBuildError(f"The pinned CUDA compilers do not support the selected target sm_{sm}.")
    toolkit = "12.9" if sm in (103, 121) else "12.8"
    root = directory / "engine"
    root.mkdir(parents=True, exist_ok=True)
    with _install_lock(root):
        engine = _engine(directory)
        marker = engine / "active"
        previous = marker.read_text().strip() if marker.is_file() else None
        try:
            try:
                _install(directory, sm, driver, toolkit)
            except (OSError, subprocess.SubprocessError, tarfile.TarError) as exc:
                raise EngineBuildError(f"Could not install the CUDA GGUF engine for sm_{sm}: {exc}") from exc
            yield
        except BaseException:
            if previous is None:
                marker.unlink(missing_ok=True)
            else:
                _activate(engine, previous)
            raise


def _install(directory, sm, driver, toolkit):
    engine = _engine(directory)
    engine.mkdir(exist_ok=True)
    managed = "cuda" + toolkit
    cache = sorted(engine.glob(f"sm_{sm}-system-*"))
    cache.extend([engine / f"sm_{sm}-system", engine / f"sm_{sm}-{managed}"])
    for candidate in cache:
        binary = candidate / _binary()
        if binary.is_file():
            system = candidate.name.startswith(f"sm_{sm}-system")
            prefix = _system_root(binary) if system else directory / "engine" / managed
            if prefix is None:
                continue
            try:
                _check(binary, prefix, system)
            except (OSError, subprocess.SubprocessError, EngineBuildError):
                continue
            if system and not (candidate / "cuda-root.txt").is_file():
                _write_text(candidate / "cuda-root.txt", prefix)
            _activate(engine, candidate.name)
            return

    env = _msvc_environment()
    with tempfile.TemporaryDirectory(prefix="usvg-") as tmp:
        scratch = Path(tmp)
        print(f"Preparing the Unlimited-SVG CUDA engine for sm_{sm} (driver {driver}).", flush=True)
        source = _source(scratch)
        nvcc = _system_compiler(sm)
        for name in (["system", managed] if nvcc else [managed]):
            commands, prefix = [], None
            if name == managed:
                print(f"Installing the local CUDA {toolkit} build tools.", flush=True)
                commands, nvcc, prefix = _managed_tools(directory, toolkit, env)
            else:
                prefix = _cuda_root(nvcc)
            print(f"Building llama-server for sm_{sm} with {nvcc}.", flush=True)
            try:
                result = _build(source, scratch / name, sm, nvcc, commands, env)
                _check(result, prefix, name == "system")
            except (OSError, subprocess.SubprocessError, EngineBuildError) as exc:
                if name == "system":
                    print(f"The system CUDA build failed ({exc}). Trying the pinned CUDA toolkit.", flush=True)
                    continue
                raise
            selected = f"sm_{sm}-{name}"
            if name == "system":
                # Keep a previous toolkit/binary pair intact during validation
                # when the machine switches to another system CUDA installation.
                selected += "-" + hashlib.sha256(os.fsencode(prefix)).hexdigest()[:16]
            dest = engine / selected
            dest.mkdir(exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest, delete=False) as file:
                staged = Path(file.name)
            try:
                shutil.copy2(result, staged)
                if name == "system":
                    _write_text(dest / "cuda-root.txt", prefix)
                os.replace(staged, dest / _binary())
            finally:
                staged.unlink(missing_ok=True)
            _activate(engine, selected)
            return
