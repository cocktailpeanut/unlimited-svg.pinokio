"""Install the platform's inference dependencies and pinned local model files."""
import ctypes
import os
import platform
import re
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import mkstemp

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
MLX_REV = "943c534e25cb869bb7d755e813a2fa996ecdcc78"
GGUF_REPO = "Nairod785/Unlimited-SVG-GGUF"
GGUF_REVISION = "5af350dc5e7b836ba2c0aafde1afc21fa713f354"
GGUF_Q5_REPO = "Xylolabs/Unlimited-SVG-GGUF"
GGUF_Q5_REVISION = "8c07179d6640d0fbd4c38e603d65e4a99ca2d3a2"
GGUF_Q5 = "Unlimited-SVG-Q5_K_M.gguf"
GGUF_Q8 = "Unlimited-SVG-Q8_0.gguf"
GGUF_Q4 = "Unlimited-SVG-Q4_K_M.gguf"
GGUF_PROJECTOR = "mmproj-Unlimited-SVG-BF16.gguf"
# The older T4 CLI uses a different projector with the same filename.
GGUF_SERVER_PROJECTOR = Path("vision-2048") / GGUF_PROJECTOR
GGUF_FULL_BATCH_MIB = 9 * 1024
MEMORY_ERROR = re.compile(r"out of memory|failed to allocate|cudaMalloc failed", re.I)


def backend():
    ready = Path(sys.prefix) / "ready"
    if ready.is_file():
        kind = ready.read_text(encoding="utf-8", errors="replace").strip()
        if kind in {"mlx", "fp8", "fp16", "gguf"}:
            return kind
    raise RuntimeError("Run Install in Pinokio to prepare the Unlimited SVG backend.")


def cuda_visible_targets():
    """Enumerate CUDA's own device ordinals, including any visibility mask."""
    try:
        cuda = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        raise RuntimeError("Could not load the NVIDIA driver to identify the visible GPUs.") from exc

    def check(status):
        if status:
            raise RuntimeError(f"Could not enumerate CUDA devices (driver error {status}). Check CUDA_VISIBLE_DEVICES.")

    count = ctypes.c_int()
    check(cuda.cuInit(0))
    check(cuda.cuDeviceGetCount(ctypes.byref(count)))
    targets = []
    for ordinal in range(count.value):
        device, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        check(cuda.cuDeviceGet(ctypes.byref(device), ordinal))
        # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR and _MINOR in cuda.h.
        check(cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, device))
        check(cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, device))
        targets.append(f"sm_{major.value}{minor.value}")
    if not targets:
        raise RuntimeError("No CUDA devices are visible. Check CUDA_VISIBLE_DEVICES.")
    return targets


def select_backend():
    machine = platform.machine().lower()
    if sys.platform == "darwin" and machine == "arm64":
        return "mlx", None, None
    if sys.platform not in ("linux", "win32") or machine not in ("amd64", "x86_64"):
        raise RuntimeError("Use an Apple Silicon Mac or a Windows/Linux x64 NVIDIA machine.")
    if os.environ.get("SVG_GPU") not in (None, "", "nvidia"):
        raise RuntimeError("Select an NVIDIA GPU for the Windows/Linux backend.")
    target = os.environ.get("SVG_GPU_TARGET")
    driver = os.environ.get("SVG_GPU_DRIVER")
    query = ["nvidia-smi", "--query-gpu=compute_cap,driver_version", "--format=csv,noheader,nounits"]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        raise RuntimeError("CUDA_VISIBLE_DEVICES hides all NVIDIA GPUs. Select a GPU before running Install.")
    single_uuid = re.fullmatch(r"GPU-[\da-fA-F-]+", visible or "")
    if single_uuid:
        query.extend(["--id", visible])
    try:
        listing = subprocess.check_output(query, text=True, stderr=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.SubprocessError):
        listing = ""
    # Some older Pinokio versions supplied a GPU family instead of the exact SM.
    # Keep Pinokio's selection on mixed machines. On a homogeneous machine the
    # physical capability is unambiguous and the compiler needs its exact value.
    rows = re.findall(r"^(\d+)\.(\d+),\s*([\d.]+)\s*$", listing, re.MULTILINE)
    targets = list(dict.fromkeys(f"sm_{major}{minor}" for major, minor, _ in rows))
    drivers = {version for _, _, version in rows}
    if len(targets) > 1 or (visible is not None and not (single_uuid and targets)):
        # nvidia-smi enumerates physical GPUs even when CUDA filters or reorders them.
        targets = cuda_visible_targets()
    if targets and target not in targets:
        if target:
            print(f"Pinokio reported {target}. Using the visible NVIDIA target {targets[0]}.", flush=True)
        target = targets[0]
    if not driver and len(drivers) == 1:
        driver = drivers.pop()
    match = re.fullmatch(r"sm_(\d+)", target or "")
    if not match or not driver:
        raise RuntimeError("Could not determine the selected NVIDIA architecture and driver. "
                           "Check nvidia-smi and the GPU selected in Pinokio, then retry Install.")
    return "gguf", int(match[1]), driver


def install(*packages):
    subprocess.run(["uv", "pip", "install", "--python", sys.executable, *packages], check=True)


def download(repo, rev, target, *files):
    subprocess.run(["hf", "download", repo, *files, "--revision", rev, "--local-dir", str(target)], check=True)


def gguf_executable(directory):
    # Previously installed Colab T4 conversions can finish using their pinned CLI.
    return directory / "7897280dfdb1a55a54de95558ceda3ff5692aea9" / "bin" / "llama-mtmd-cli"


def gguf_environment(directory):
    paths = [str(gguf_executable(directory).parent)]
    if os.environ.get("LD_LIBRARY_PATH"):
        paths.append(os.environ["LD_LIBRARY_PATH"])
    return {**os.environ, "LD_LIBRARY_PATH": os.pathsep.join(paths)}


def gguf_device(directory, *, legacy=False):
    if legacy:
        binary, environment = gguf_executable(directory), gguf_environment(directory)
        sm = 75
    else:
        from gguf_engine import server_environment, server_executable, server_sm
        binary, environment = server_executable(directory), server_environment(directory)
        sm = server_sm(directory)
    try:
        listing = subprocess.check_output(
            [str(binary), "--list-devices"], env=environment, encoding="utf-8", errors="replace",
            stderr=subprocess.STDOUT, timeout=30,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"The GGUF engine could not enumerate CUDA devices (exit {exc.returncode}).\n"
                           + (exc.output or "")[-1500:]) from exc
    # Read CUDA's visible ordinals. These can differ from nvidia-smi indices,
    # especially when CUDA_VISIBLE_DEVICES filters or reorders the cards.
    capabilities = {index: int(major + minor) for index, major, minor in re.findall(
        r"Device (\d+):[^\n]*compute capability (\d+)\.(\d+),", listing)}
    devices = re.findall(r"^\s*CUDA(\d+):[^\n]*\(\d+ MiB, (\d+) MiB free\)\s*$", listing, re.MULTILINE)
    for index, free in devices:
        if capabilities.get(index) == sm or (not capabilities and len(devices) == 1):
            return "CUDA" + index, int(free)
    raise RuntimeError(f"The GGUF engine could not find the selected sm_{sm} GPU. "
                       "Check Pinokio's selected GPU and CUDA_VISIBLE_DEVICES.\n" + listing[-1500:])


def write_marker(path, value):
    fd, temp = mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as marker:
            marker.write(value)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def gguf_model_name(directory):
    name = (directory / "model.txt").read_text(encoding="utf-8").strip()
    if name not in (GGUF_Q5, GGUF_Q8, GGUF_Q4):
        raise RuntimeError("Unrecognized installed GGUF model. Run Update in Pinokio.")
    return name


def prepare_gguf(directory, sm, driver):
    from gguf_engine import prepared_server

    directory.mkdir(parents=True, exist_ok=True)
    with prepared_server(directory, sm, driver):
        prepare_gguf_model(directory, sm, driver)


def prepare_gguf_model(directory, sm, driver):
    device, free = gguf_device(directory)
    if free < 7 * 1024:
        candidates = (GGUF_Q4,)
    elif sm == 75 or free < GGUF_FULL_BATCH_MIB:
        candidates = (GGUF_Q5, GGUF_Q4)
    else:
        candidates = (GGUF_Q8, GGUF_Q5, GGUF_Q4)
    download(GGUF_REPO, GGUF_REVISION, (directory / GGUF_SERVER_PROJECTOR).parent, GGUF_PROJECTOR)
    install("pillow==13.0.0")
    from gguf_runner import GGUFRunner

    for model in candidates:
        print(f"Checking {model} on {device} sm_{sm} ({free:,} MiB free, driver {driver}).", flush=True)
        repo, rev = (GGUF_Q5_REPO, GGUF_Q5_REVISION) if model == GGUF_Q5 else (GGUF_REPO, GGUF_REVISION)
        download(repo, rev, directory, model)
        try:
            with closing(GGUFRunner(directory, model_name=model)) as runner:
                runner.probe()
            write_marker(directory / "model.txt", model)
            return
        except RuntimeError as exc:
            if model == candidates[-1] or not MEMORY_ERROR.search(str(exc)):
                raise
            print("The image check exceeded the available GPU memory. Trying a smaller GGUF.", flush=True)


def setup():
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("The installer requires Python 3.12 in the Pinokio environment.")
    kind, sm, driver = select_backend()
    target = MODELS / kind
    if kind == "mlx":
        install("mlx-vlm==0.8.1", "mlx==0.32.5", "transformers==5.24.1")
        download("dennny123/Unlimited-SVG-mlx-8bit", MLX_REV, target)
        import mlx.core as mx
        if not mx.metal.is_available():
            raise RuntimeError("MLX needs an available Apple Metal device.")
        from mlx_vlm import load, stream_generate
    else:
        prepare_gguf(target, sm, driver)
    write_marker(Path(sys.prefix) / "ready", kind)
    print("Installed Unlimited SVG (" + kind + ").", flush=True)


if __name__ == "__main__":
    try:
        setup()
    except Exception as exc:
        sys.exit(f"Error: {exc}")
