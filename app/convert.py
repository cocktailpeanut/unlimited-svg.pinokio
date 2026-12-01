"""Local image preparation and image-to-SVG inference."""
import re
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from PIL import Image, ImageOps, UnidentifiedImageError
from setup_backend import MODELS, backend


class ConversionError(Exception):
    pass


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

    def generate(self, image):
        if self.model is None:
            sys.path.insert(0, str(self.directory))
            if self.kind == "mlx":
                from mlx_vlm import load
                import sam_chunked_attention
                sam_chunked_attention.apply()
                self.model, self.processor = load(str(self.directory))
            else:
                from transformers import AutoTokenizer
                from experiment import chunk_vision_attention, load_model
                tokenizer = AutoTokenizer.from_pretrained(self.directory, trust_remote_code=True)
                model, _ = load_model("fp8", self.directory / "model.safetensors")
                chunk_vision_attention(model, 512)
                self.model, self.processor = model, tokenizer

        if self.kind == "fp8":
            from experiment import infer_svg_text
            raw, _, _ = infer_svg_text(self.model, self.processor, image, 30000)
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
                raw = "".join(chunk.text for chunk in chunks)
        return extract_svg(raw)
