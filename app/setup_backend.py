"""Install the platform's inference dependencies and pinned local model files."""
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
MLX_REV = "943c534e25cb869bb7d755e813a2fa996ecdcc78"
FP8_REV = "2b3e7317ce4d119aca08bdef255c2c27e4e5362c"


def backend():
    machine = platform.machine().lower()
    if sys.platform == "darwin" and machine == "arm64":
        return "mlx"
    if sys.platform in ("linux", "win32") and machine in ("amd64", "x86_64"):
        return "fp8"
    raise RuntimeError("Use an Apple Silicon Mac or a Windows/Linux x64 PC with an FP8-capable NVIDIA GPU.")


def install(*packages):
    subprocess.run(["uv", "pip", "install", "--python", sys.executable, *packages], check=True)


def download(repo, rev, target):
    subprocess.run(["hf", "download", repo, "--revision", rev, "--local-dir", str(target)], check=True)


def setup():
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("The installer requires Python 3.12 in the Pinokio environment.")
    kind = backend()
    ready = Path(sys.prefix) / "ready"
    ready.unlink(missing_ok=True)
    target = MODELS / kind
    if kind == "mlx":
        install("mlx-vlm==0.8.1", "mlx==0.32.5", "transformers==5.24.1")
        download("dennny123/Unlimited-SVG-mlx-8bit", MLX_REV, target)
        import mlx.core as mx
        if not mx.metal.is_available():
            raise RuntimeError("MLX needs an available Apple Metal device.")
        from mlx_vlm import load, stream_generate
    else:
        # Match the CUDA 13 build used by the FP8 runner and its TorchAO checkpoint.
        install("torch==2.12.1", "torchvision==0.27.1", "--index-url", "https://download.pytorch.org/whl/cu130")
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
            raise RuntimeError("The FP8 backend requires an NVIDIA GPU with compute capability 8.9+ and a CUDA 13 compatible driver.")
        download("Essid/Unlimited-SVG-FP8", FP8_REV, target)
        install("-r", str(target / "requirements-inference.txt"))
        sys.path.insert(0, str(target))
        from experiment import probe
        probe("fp8")
    ready.write_text(kind, encoding="utf-8")
    print("Installed Unlimited SVG (" + kind + ").", flush=True)


if __name__ == "__main__":
    try:
        setup()
    except Exception as exc:
        sys.exit(f"Error: {exc}")
