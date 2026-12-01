"""Exercise the streaming protocol without loading a model."""
import http.client
import importlib.util
import json
import sys
import threading
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
from convert import ConversionError, Converter


class StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("svg_test_server", APP / "server.py")
        cls.server = importlib.util.module_from_spec(spec)
        with patch.object(Converter, "__init__", return_value=None):
            spec.loader.exec_module(cls.server)
        image = BytesIO()
        Image.new("RGB", (1, 1)).save(image, format="PNG")
        cls.png = image.getvalue()
        cls.httpd = cls.server.ThreadingHTTPServer(("127.0.0.1", 0), cls.server.Handler)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.thread.join()
        cls.httpd.server_close()
        cls.server.worker.shutdown()

    def post(self):
        conn = http.client.HTTPConnection(*self.httpd.server_address, timeout=5)
        self.addCleanup(conn.close)
        conn.request("POST", "/api/convert", body=self.png, headers={
            "Content-Type": "image/png", "Accept": "application/x-ndjson",
        })
        return conn.getresponse()

    def test_drawing_reaches_client_before_model_finishes(self):
        finish = threading.Event()
        svg = '<svg xmlns="http://www.w3.org/2000/svg"><circle r="7"/></svg>'

        def generate(image, on_text):
            on_text('<svg xmlns="http://www.w3.org/2000/svg">\n')
            if not finish.wait(5):
                raise AssertionError("Preview was buffered")
            return svg.encode()

        with patch.object(self.server.converter, "generate", side_effect=generate):
            try:
                response = self.post()
                self.assertEqual(response.status, 200)
                self.assertIn("application/x-ndjson", response.getheader("Content-Type"))
                self.assertIn("text", json.loads(response.readline()))
                self.assertEqual(self.post().status, 409)
            finally:
                finish.set()
            self.assertEqual(json.loads(response.read()), {"svg": svg})

    def test_generation_error_is_a_terminal_record(self):
        def generate(image, on_text):
            on_text("<svg>")
            raise ConversionError("Incomplete drawing")

        with patch.object(self.server.converter, "generate", side_effect=generate):
            records = [json.loads(line) for line in self.post().read().splitlines()]
        self.assertEqual(records, [{"text": "<svg>"}, {"error": "Incomplete drawing"}])
