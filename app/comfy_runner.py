"""Run the upstream Unlimited-SVG ComfyUI model inside the local converter."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from setup_backend import download, write_marker

CORE = "1271d3652df7a0f8a3f574587e11ddebb7d9c2b9"
NODE = "b3efe756c2cbecbb97b829fefc42c1463f889205"
WEIGHTS = "078498ddb3bc8b06fe9df37be9a9ef6d85e08411"
CHECKPOINT = "text_encoders/unlimited_svg_bf16.safetensors"


def checkout(parent, repo, revision):
    dest = parent / revision
    if dest.is_dir():
        return dest
    with TemporaryDirectory(dir=parent) as temp:
        staged = Path(temp) / "source"
        subprocess.run(["git", "init", "--quiet", str(staged)], check=True)
        git = ["git", "-C", str(staged)]
        subprocess.run([*git, "fetch", "--quiet", "--depth=1", f"https://github.com/{repo}.git", revision], check=True)
        subprocess.run([*git, "checkout", "--quiet", "--detach", revision], check=True)
        try:
            staged.rename(dest)
        except OSError:
            if not dest.is_dir():
                raise
    return dest


def torch_packages(sm, driver):
    major = int(driver.split(".")[0])
    if major >= 580:
        return "cu130", "2.12.1", "0.27.1"
    if major >= 570:
        return "cu128", "2.10.0", "0.25.0"
    if sm < 100 and major >= 525:
        return "cu126", "2.10.0", "0.25.0"
    raise RuntimeError(f"Update the NVIDIA driver for sm_{sm} before installing ComfyUI (current driver {driver}).")


def prepare(directory, sm, driver):
    wheel, torch_version, vision_version = torch_packages(sm, driver)
    kind = f"comfy-{wheel}"
    env = Path(sys.prefix) / kind
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        subprocess.run(["uv", "venv", "--python", sys.executable, str(env)], check=True)
    directory.mkdir(parents=True, exist_ok=True)
    core = checkout(directory, "Comfy-Org/ComfyUI", CORE)
    checkout(directory, "Nynxz/ComfyUI-UnlimitedSVG", NODE)
    print(f"Installing ComfyUI with prebuilt PyTorch {wheel} for sm_{sm}.", flush=True)
    install = ["uv", "pip", "install", "--python", str(python), "--only-binary", ":all:"]
    torch_pins = [f"torch=={torch_version}+{wheel}", f"torchvision=={vision_version}+{wheel}"]
    subprocess.run([*install, "--torch-backend", wheel, *torch_pins, "-r", str(core / "requirements.txt")], check=True)
    download("nynxz/Unlimited-SVG", WEIGHTS, directory, CHECKPOINT)
    subprocess.run([str(python), __file__, str(directory), str(sm)], check=True)
    write_marker(env / "gpu-sm", str(sm))
    write_marker(env / "ready", "comfy")
    return kind


class ComfyRunner:
    def __init__(self, directory, sm=None):
        import torch
        directory = Path(directory)
        if sm is None:
            sm = int((Path(sys.prefix) / "gpu-sm").read_text())
        for index in range(torch.cuda.device_count()):
            major, minor = torch.cuda.get_device_capability(index)
            if major * 10 + minor == sm:
                torch.cuda.set_device(index)
                break
        else:
            raise RuntimeError(f"PyTorch cannot see the selected sm_{sm} NVIDIA GPU. Check CUDA_VISIBLE_DEVICES.")
        self._load(directory, torch.device("cuda", index))

    def _load(self, directory, device):
        import torch
        sys.path[:0] = [str(directory / CORE), str(directory / NODE)]
        import comfy.sd
        import comfy.utils
        from unlimited_svg import integration
        integration.register()
        weights = comfy.utils.load_torch_file(str(directory / CHECKPOINT), safe_load=True)
        self.clip = comfy.sd.load_text_encoder_state_dicts(
            [weights], model_options={"load_device": device, "dtype": torch.bfloat16})
        if self.clip.patcher.load_device != device:
            raise RuntimeError(f"ComfyUI selected {self.clip.patcher.load_device} instead of {device}.")
        print(f"ComfyUI loaded {Path(CHECKPOINT).name} for {device}.", flush=True)

    def generate(self, image, on_text=None, max_tokens=30000):
        import comfy.model_management
        import comfy.ops
        import numpy as np
        import torch
        from tokenizers.decoders import DecodeStream
        from unlimited_svg import integration
        from unlimited_svg.model import DEFAULT_PROMPT

        started = monotonic()
        first_text = None
        clip = self.clip
        pixels = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0)
        tokens = clip.tokenize(DEFAULT_PROMPT, image=pixels, image_size=2048)
        model = clip.cond_stage_model
        device = clip.patcher.load_device
        # The upstream sampler already returns a host integer. Reuse it for preview
        # without a second GPU sync or decoding the entire SVG on each token.
        sample = integration._sample_next_token
        if on_text:
            decoder = DecodeStream(skip_special_tokens=True)

            def stream_sample(*args):
                nonlocal first_text
                token = sample(*args)
                fragment = decoder.step(clip.tokenizer.tok, token)
                if fragment:
                    if first_text is None:
                        first_text = monotonic()
                    on_text(fragment)
                return token

        with torch.inference_mode():
            model.reset_clip_options()
            clip.load_model(tokens)
            model.set_clip_options({"layer": None, "execution_device": device})
            with comfy.model_management.cuda_device_context(device), comfy.ops.use_quantized_matmul(model, device):
                # The HTTP converter serializes requests. Restore the upstream
                # sampler on disconnect or failure before another request enters.
                if on_text:
                    integration._sample_next_token = stream_sample
                try:
                    ids = model.generate(tokens, do_sample=False, temperature=0, max_length=max_tokens)
                finally:
                    if on_text:
                        integration._sample_next_token = sample
        text = clip.decode(ids, skip_special_tokens=True)
        preview = f", first text at {first_text - started:.2f}s" if first_text is not None else ""
        print(f"ComfyUI generated {len(ids)} tokens in {monotonic() - started:.2f}s{preview}.", flush=True)
        return text


def probe(runner):
    from PIL import Image, ImageDraw
    from convert import extract_svg

    image = Image.new("RGB", (256, 256), "white")
    ImageDraw.Draw(image).ellipse((48, 48, 208, 208), fill="red")
    fragments = []
    output = runner.generate(image, fragments.append, max_tokens=512)
    svg = extract_svg(output)
    if "".join(fragments) != output:
        raise RuntimeError("ComfyUI live preview did not match the generated SVG.")
    print(f"ComfyUI image probe passed ({len(svg)} SVG bytes, {len(fragments)} live updates).", flush=True)


if __name__ == "__main__":
    probe(ComfyRunner(Path(sys.argv[1]), int(sys.argv[2])))
