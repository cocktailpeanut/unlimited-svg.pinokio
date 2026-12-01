"""Install the platform's inference dependencies and pinned local model files."""
import os
import platform
import re
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
MLX_REV = "943c534e25cb869bb7d755e813a2fa996ecdcc78"
FP8_REV = "2b3e7317ce4d119aca08bdef255c2c27e4e5362c"
BAIDU_REV = "b639846504cd82058351bd2db65da17c4a848b6c"


def backend():
    ready = Path(sys.prefix) / "ready"
    if ready.is_file():
        kind = ready.read_text(encoding="utf-8", errors="replace").strip()
        if kind in {"mlx", "fp8", "fp16"}:
            return kind
    raise RuntimeError("Run Install in Pinokio to prepare the Unlimited SVG backend.")


def select_cuda(target, driver):
    match = re.fullmatch(r"sm_(\d+)", target or "")
    sm = int(match[1]) if match else None
    branch = (driver or "").partition(".")[0]
    major = int(branch) if branch.isdigit() else None
    if major is not None and major < 525:
        raise RuntimeError(f"NVIDIA driver {driver} is too old for the CUDA 12 wheels.")
    if sm in (75, 80, 86):
        return "fp16", "cu124"
    if target and (sm is None or sm < 89):
        raise RuntimeError(f"Unsupported NVIDIA target {target}. Expected sm_75, sm_80, sm_86 or sm_89 and newer.")
    if major is not None and major < 580:
        if sm is not None and sm >= 100:
            raise RuntimeError(f"{target} requires the CUDA 13 build of PyTorch and an R580 or newer driver.")
        return "fp8", "cu126"
    return "fp8", "cu130"


def select_backend():
    machine = platform.machine().lower()
    if sys.platform == "darwin" and machine == "arm64":
        return "mlx", None
    if sys.platform not in ("linux", "win32") or machine not in ("amd64", "x86_64"):
        raise RuntimeError("Use an Apple Silicon Mac or a Windows/Linux x64 NVIDIA machine.")
    if os.environ.get("SVG_GPU") not in (None, "", "nvidia"):
        raise RuntimeError("Select an NVIDIA GPU for the Windows/Linux backend.")
    target = os.environ.get("SVG_GPU_TARGET")
    driver = os.environ.get("SVG_GPU_DRIVER")
    if not target or not driver:
        # Older Pinokio runtimes can omit these fields. Only infer a missing
        # value when nvidia-smi reports a single, unambiguous GPU.
        try:
            listing = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=compute_cap,driver_version", "--format=csv,noheader,nounits"],
                text=True, stderr=subprocess.DEVNULL, timeout=5,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            listing = ""
        single = re.fullmatch(r"(\d+)\.(\d+),\s*([\d.]+)", listing)
        if single:
            target = target or f"sm_{single[1]}{single[2]}"
            driver = driver or single[3]
    return select_cuda(target, driver)


def install(*packages):
    subprocess.run(["uv", "pip", "install", "--python", sys.executable, *packages], check=True)


def download(repo, rev, target, *files):
    subprocess.run(["hf", "download", repo, *files, "--revision", rev, "--local-dir", str(target)], check=True)


def setup():
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("The installer requires Python 3.12 in the Pinokio environment.")
    ready = Path(sys.prefix) / "ready"
    ready.unlink(missing_ok=True)
    kind, wheel = select_backend()
    target = MODELS / kind
    if kind == "mlx":
        install("mlx-vlm==0.8.1", "mlx==0.32.5", "transformers==5.24.1")
        download("dennny123/Unlimited-SVG-mlx-8bit", MLX_REV, target)
        import mlx.core as mx
        if not mx.metal.is_available():
            raise RuntimeError("MLX needs an available Apple Metal device.")
        from mlx_vlm import load, stream_generate
    else:
        print(f"Installing the {kind.upper()} backend with PyTorch {wheel}.", flush=True)
        torch_version, vision_version = ("2.6.0", "0.21.0") if kind == "fp16" else ("2.12.1", "0.27.1")
        packages = [f"torch=={torch_version}+{wheel}", f"torchvision=={vision_version}+{wheel}"]
        if kind == "fp8" and sys.platform == "linux":
            packages.append(f"torchao==0.18.0+{wheel}")
        install(*packages, "--index-url", f"https://download.pytorch.org/whl/{wheel}")
        if kind == "fp16" and find_spec("torchao") is not None:
            # A restored FP8 environment contains TorchAO for Torch 2.12.
            # Transformers imports it automatically, which breaks Torch 2.6.
            subprocess.run(["uv", "pip", "uninstall", "--python", sys.executable, "torchao"], check=True)
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(f"PyTorch {wheel} could not access CUDA. Check the selected GPU and its NVIDIA driver.")
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        print(f"Using {props.name} (compute {props.major}.{props.minor}, {props.total_memory / 2**30:.1f} GiB).", flush=True)
        if kind == "fp8":
            if (props.major, props.minor) < (8, 9):
                raise RuntimeError(f"The CUDA-visible {props.name} cannot run FP8. Check the GPU selected by Pinokio.")
            download("Essid/Unlimited-SVG-FP8", FP8_REV, target)
            install("-r", str(target / "requirements-inference.txt"))
            sys.path.insert(0, str(target))
            from experiment import probe
            probe("fp8")
        else:
            # The original checkpoint has 3,336,106,240 parameters, all resident on the GPU.
            if props.total_memory < 3_336_106_240 * 2:
                raise RuntimeError(f"The FP16 weights alone need 6.7 GB of GPU memory. They do not fit on {props.name}.")
            sample = torch.ones((64, 64), device="cuda", dtype=torch.float16)
            if (sample @ sample)[0, 0].item() != 64:
                raise RuntimeError(f"The CUDA FP16 check failed on {props.name}.")
            install("transformers==4.46.3", "tokenizers==0.20.3", "safetensors==0.8.0",
                    "pillow==13.0.0", "einops==0.8.2", "addict==2.4.0", "easydict==1.14",
                    "accelerate==1.16.0", "requests==2.34.2", "huggingface_hub==0.36.0")
            download("baidu/Unlimited-SVG", BAIDU_REV, target, "--exclude", "assets/*")
            download("Essid/Unlimited-SVG-FP8", FP8_REV, target, "experiment.py")
    ready.write_text(kind, encoding="utf-8")
    print("Installed Unlimited SVG (" + kind + ").", flush=True)


if __name__ == "__main__":
    try:
        setup()
    except Exception as exc:
        sys.exit(f"Error: {exc}")
