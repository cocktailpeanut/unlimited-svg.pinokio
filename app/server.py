"""Loopback-only web UI and raw-image conversion API."""
import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

from convert import ConversionError, Converter, read_image

STATIC = Path(__file__).resolve().parent / "static"
ASSETS = {
    "/index.html": "text/html; charset=utf-8",
    "/style.css": "text/css; charset=utf-8",
    "/ui.js": "text/javascript; charset=utf-8",
    "/mark.svg": "image/svg+xml",
    "/geist.woff2": "font/woff2",
}
MAX_BYTES = 20 * 1024 * 1024
converter = Converter()
worker = ThreadPoolExecutor(max_workers=1)
busy = Lock()


class Handler(BaseHTTPRequestHandler):
    def send(self, status, body, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; object-src 'none'; base-uri 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def reply(self, status, **fields):
        self.send(status, json.dumps(fields).encode(), "application/json")

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/status":
            return self.reply(200, backend=converter.kind, busy=busy.locked())
        if path == "/":
            path = "/index.html"
        if path not in ASSETS:
            return self.reply(404, error="Page not found.")
        asset = STATIC / path[1:]
        self.send(200, asset.read_bytes(), ASSETS[path])

    def do_POST(self):
        if urlsplit(self.path).path != "/api/convert":
            return self.reply(404, error="Unknown endpoint.")
        if self.headers.get_content_type() not in {"image/png", "image/jpeg", "image/webp", "application/octet-stream"}:
            return self.reply(415, error="Send a PNG, JPEG, or WebP image.")
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if size > MAX_BYTES:
            return self.reply(413, error="Choose an image smaller than 20 MiB.")
        if size < 1:
            return self.reply(400, error="Send one image with a Content-Length header.")
        if not busy.acquire(blocking=False):
            return self.reply(409, error="Another conversion is running. Try again when it finishes.")
        try:
            try:
                self.connection.settimeout(60)
                image = read_image(self.rfile.read(size))
            except (ValueError, TimeoutError) as exc:
                return self.reply(400, error=str(exc))
            svg = worker.submit(converter.generate, image).result()
            self.send(200, svg, "image/svg+xml")
        except ConversionError as exc:
            self.reply(422, error=str(exc))
        except Exception as exc:
            traceback.print_exc()
            if "out of memory" in str(exc).lower():
                self.reply(503, error="GPU memory is full. Close other GPU apps and retry with a simpler image.")
            else:
                self.reply(500, error="Conversion failed. Check the Pinokio terminal for details.")
        finally:
            busy.release()


if __name__ == "__main__":
    if not (Path(sys.prefix) / "ready").is_file():
        sys.exit("Error: Run Install in Pinokio before starting Unlimited SVG.")
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
