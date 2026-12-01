"""Local image preparation and image-to-SVG inference."""
import re
import sys
from contextlib import closing
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from PIL import Image, ImageOps, UnidentifiedImageError
from setup_backend import MODELS, backend


class ConversionError(Exception):
    pass


class _SVGStreamer:
    """Decode the pinned ByteLevel tokenizer as UTF-8 fragments become complete."""

    def __init__(self, tokenizer, on_text):
        self.tokenizer = tokenizer
        self.on_text = on_text
        self.skip_prompt = True
        self.pending = []
        self.partial_text = ""

    def put(self, token_ids):
        if self.skip_prompt:
            self.skip_prompt = False
            return
        for token in token_ids.reshape(-1).tolist():
            if token == self.tokenizer.eos_token_id:
                continue
            text = self.tokenizer.decode([token])
            if self.pending:
                combined = self.tokenizer.decode([*self.pending, token])
                if combined == self.partial_text + text:
                    # This token starts a new character. The preceding replacement
                    # character is now final, even for genuinely invalid UTF-8.
                    self.on_text(self.partial_text)
                    self.pending.clear()
                else:
                    text = combined
            if text.endswith("\ufffd"):
                self.pending.append(token)
                self.partial_text = text
            else:
                self.pending.clear()
                if text:
                    self.on_text(text)

    def end(self):
        if self.pending:
            self.on_text(self.partial_text)
            self.pending.clear()


def read_image(data):
    try:
        with Image.open(BytesIO(data), formats=["PNG", "JPEG", "WEBP"]) as source:
            if source.width * source.height > 24_000_000:
                raise ValueError("Use an image with at most 24 megapixels.")
            rgba = ImageOps.exif_transpose(source).convert("RGBA")
            rgb = Image.new("RGB", rgba.size, "white")
            rgb.paste(rgba, mask=rgba.getchannel("A"))
            return rgb
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Choose a readable PNG, JPEG, or WebP image up to 24 megapixels.") from exc


def extract_svg(text):
    match = re.search(r"<svg\b.*</svg\s*>", text, re.DOTALL)
    if not match:
        raise ConversionError("The model returned an incomplete drawing. Try a simpler image.")
    svg = match.group()
    if "<!" in svg and re.search(r"<!\s*(DOCTYPE|ENTITY)", svg, re.I):
        raise ConversionError("The drawing contained an unsupported XML declaration.")
    try:
        root = ElementTree.fromstring(svg)
    except ElementTree.ParseError as exc:
        raise ConversionError("The model returned invalid SVG. Try a simpler image.") from exc
    if root.tag == "svg":
        root.set("xmlns", "http://www.w3.org/2000/svg")
        svg = ElementTree.tostring(root, encoding="unicode")
    elif root.tag != "{http://www.w3.org/2000/svg}svg":
        raise ConversionError("The model returned an unrecognized SVG namespace.")
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1].lower()
        if tag in {"script", "foreignobject", "iframe", "animate", "set", "animatetransform", "animatemotion"}:
            raise ConversionError("The drawing contains unsupported interactive content.")
        for key, value in elem.attrib.items():
            attr = key.rsplit("}", 1)[-1].lower()
            if attr.startswith("on") or (attr in {"href", "src"} and not value.strip().startswith("#")):
                raise ConversionError("The drawing contains an unsupported link or event.")
    return svg.encode("utf-8")


class Converter:
    def __init__(self):
        self.kind = backend()
        self.directory = MODELS / self.kind
        self.model = None
        self.processor = None

    def generate(self, image, on_text=None):
        if self.model is None:
            sys.path.insert(0, str(self.directory))
            if self.kind == "mlx":
                from mlx_vlm import load
                import sam_chunked_attention
                sam_chunked_attention.apply()
                self.model, self.processor = load(str(self.directory))
            else:
                from transformers import AutoTokenizer
                from experiment import chunk_vision_attention
                tokenizer = AutoTokenizer.from_pretrained(self.directory, trust_remote_code=True)
                if self.kind == "fp16":
                    from fp16 import load_fp16
                    model = load_fp16(self.directory)
                else:
                    from experiment import load_model
                    model, _ = load_model("fp8", self.directory / "model.safetensors")
                chunk_vision_attention(model, 512)
                self.model, self.processor = model, tokenizer

        if self.kind in ("fp8", "fp16"):
            from experiment import infer_svg_text
            original_generate = self.model.generate
            try:
                if on_text is not None:
                    streamer = _SVGStreamer(self.processor, on_text)
                    self.model.generate = partial(original_generate, streamer=streamer)
                raw, _, _ = infer_svg_text(self.model, self.processor, image, 30000)
            finally:
                self.model.generate = original_generate
        else:
            from mlx_vlm import stream_generate
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "input.png"
                ImageOps.pad(image, (2048, 2048), method=Image.Resampling.BICUBIC,
                             color=(127, 127, 127)).save(path)
                chunks = stream_generate(
                    self.model, self.processor, "<image> SVG:", image=[str(path)],
                    image_size=2048, base_size=2048, cropping=False, inference_mode=False,
                    max_tokens=30000, temperature=0.0,
                )
                parts = []
                with closing(chunks):
                    for chunk in chunks:
                        if chunk.text:
                            parts.append(chunk.text)
                            if on_text is not None:
                                on_text(chunk.text)
                raw = "".join(parts)
        return extract_svg(raw)
