"""Loopback-only HTTP API and Vite production asset server."""

from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from .reader import PreviewDataReader


DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"


class PreviewHttpServer:
    def __init__(
        self, root: str | Path, default_run: str | None = None, model_name: str = "", port: int = 0,
    ):
        if not (DIST / "index.html").is_file():
            raise RuntimeError("Preview assets missing. Run: cd frontend; npm install; npm run build")
        reader = PreviewDataReader(root, default_run, model_name)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def send_data(self, data: bytes, content_type: str, status: int = 200):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'")
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def send_json(self, value, status=200):
                self.send_data(json.dumps(value, ensure_ascii=False).encode("utf-8"),
                               "application/json; charset=utf-8", status)

            def do_GET(self):
                # Reject DNS rebinding and cross-site reads of private conversation logs.
                host = self.headers.get("Host", "")
                if host not in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}:
                    self.send_json({"error": "Local requests only"}, 403)
                    return
                origin = self.headers.get("Origin")
                if origin and origin != f"http://{host}":
                    self.send_json({"error": "Cross-origin requests are not allowed"}, 403)
                    return
                url = urlsplit(self.path)
                path = unquote(url.path)
                try:
                    if path.startswith("/api/"):
                        parts = path.strip("/").split("/")
                        query = parse_qs(url.query)
                        after = int(query.get("after", ["0"])[0])
                        if after < 0:
                            raise ValueError("Invalid cursor")
                        revision = query.get("revision", [""])[0]
                        if parts == ["api", "runs"]:
                            self.send_json(reader.runs())
                        elif len(parts) == 3 and parts[:2] == ["api", "runs"]:
                            self.send_json(reader.run(parts[2], after, revision))
                        elif len(parts) == 6 and parts[:2] == ["api", "runs"] and parts[3] == "sessions":
                            self.send_json(reader.messages(parts[2], parts[4], parts[5], after, revision))
                        else:
                            self.send_json({"error": "Unknown endpoint"}, 404)
                        return
                    asset = (DIST / ("index.html" if path == "/" else path.lstrip("/"))).resolve()
                    if not asset.is_relative_to(DIST) or not asset.is_file():
                        raise FileNotFoundError()
                    content_type = mimetypes.guess_type(asset.name)[0] or "application/octet-stream"
                    if asset.suffix in {".js", ".mjs"}:
                        content_type = "text/javascript"
                    self.send_data(asset.read_bytes(), content_type)
                except ValueError:
                    self.send_json({"error": "Invalid request"}, 400)
                except FileNotFoundError:
                    self.send_json({"error": "Not found"}, 404)
                except OSError:
                    self.send_json({"error": "Log file is temporarily unavailable; retry shortly"}, 503)

        self.http = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True, name="cleanverse-preview")
        self.url = f"http://127.0.0.1:{self.http.server_port}/"

    def start(self, open_browser: bool = True):
        self.thread.start()
        print(f"Preview: {self.url}", flush=True)
        if open_browser:
            webbrowser.open(self.url)
        return self

    def wait(self):
        print("Preview remains available. Press Ctrl+C to exit.", flush=True)
        try:
            while self.thread.is_alive():
                self.thread.join(timeout=1)
        except KeyboardInterrupt:
            pass

    def close(self):
        if self.thread.is_alive():
            self.http.shutdown()
        self.http.server_close()
        if self.thread.is_alive():
            self.thread.join(timeout=2)


def main():
    parser = argparse.ArgumentParser(description="Browse existing workflow logs without starting a task")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.yaml")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    import yaml
    config_path = args.config.resolve()
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    root = config_path.parent / config["workspace"]["root"]
    server = PreviewHttpServer(
        root, model_name=str(config.get("model", "")), port=args.port,
    ).start(open_browser=not args.no_browser)
    try:
        server.wait()
    finally:
        server.close()


if __name__ == "__main__":
    main()
