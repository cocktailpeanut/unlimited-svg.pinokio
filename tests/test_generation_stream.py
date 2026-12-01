import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from convert import Converter, _SVGStreamer


class Tokens(list):
    def reshape(self, *shape):
        return self

    def tolist(self):
        return list(self)


class ByteTokenizer:
    eos_token_id = 256

    def decode(self, ids):
        return bytes(ids).decode("utf-8", "replace")


class GenerationStreamTests(unittest.TestCase):
    def test_split_unicode_and_replacement_characters(self):
        tokenizer = ByteTokenizer()
        for data in [b"<svg/>", "😀�界�".encode(), b"\xe2\x82\xffZ\xf0\x9f"]:
            chunks = []
            streamer = _SVGStreamer(tokenizer, chunks.append)
            streamer.put(Tokens([97, 98]))
            for byte in data:
                streamer.put(Tokens([byte]))
            streamer.put(Tokens([tokenizer.eos_token_id]))
            streamer.end()
            self.assertEqual("".join(chunks), data.decode("utf-8", "replace"))
            if data == b"<svg/>":
                self.assertEqual(chunks, list("<svg/>"))

    def test_nvidia_stream_uses_existing_generation_and_restores_it_after_disconnect(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg"><text>😀</text></svg>'
        events = []

        def generate(*, streamer=None):
            events.append("start")
            if streamer is not None:
                streamer.put(Tokens([97]))
                for byte in svg.encode():
                    streamer.put(Tokens([byte]))
                streamer.end()
            events.append("finish")
            return svg

        def infer_svg_text(model, tokenizer, image, limit):
            self.assertEqual(limit, 30000)
            return model.generate(), 1, 0

        with patch.dict(sys.modules, {"experiment": SimpleNamespace(infer_svg_text=infer_svg_text)}):
            for kind in ("fp8", "fp16"):
                converter = Converter.__new__(Converter)
                converter.kind = kind
                converter.processor = ByteTokenizer()
                converter.model = SimpleNamespace(generate=generate)
                events.clear()
                self.assertEqual(converter.generate(None, events.append), svg.encode())
                self.assertEqual(events[0], "start")
                self.assertEqual("".join(events[1:-1]), svg)
                self.assertEqual(events[-1], "finish")
                self.assertIs(converter.model.generate, generate)

                def disconnect(_text):
                    raise BrokenPipeError

                with self.assertRaises(BrokenPipeError):
                    converter.generate(None, disconnect)
                self.assertIs(converter.model.generate, generate)
                self.assertEqual(converter.generate(None), svg.encode())

    def test_mlx_forwards_nonempty_chunks_before_resuming_the_generator(self):
        chunks = ['<svg xmlns="http://www.w3.org/2000/svg">', "<path/>", "</svg>"]
        received = []

        def stream_generate(model, processor, prompt, **options):
            self.assertEqual(prompt, "<image> SVG:")
            self.assertEqual(options["max_tokens"], 30000)
            for index, text in enumerate(chunks):
                yield SimpleNamespace(text="")
                yield SimpleNamespace(text=text)
                self.assertEqual(received, chunks[:index + 1])

        converter = Converter.__new__(Converter)
        converter.kind, converter.model, converter.processor = "mlx", object(), object()
        with patch.dict(sys.modules, {"mlx_vlm": SimpleNamespace(stream_generate=stream_generate)}):
            result = converter.generate(Image.new("RGB", (4, 2)), received.append)
        self.assertEqual(result, "".join(chunks).encode())
