"""Exit-route page on http://127.0.0.1:8880/ ; reads the shared map from the Hive (read-only)."""
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
HIVE = "http://127.0.0.1:8800"
PAGE = Path(__file__).resolve().parent.parent / "vdog/hive/map/evac.html"
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        try:
            if self.path.split("?")[0] in ("/state", "/frame.jpg", "/route"):
                with urllib.request.urlopen(HIVE + self.path, timeout=2) as r:
                    body, ctype = r.read(), r.headers.get("Content-Type", "application/json")
            else:
                body, ctype = PAGE.read_bytes(), "text/html; charset=utf-8"
            self.send_response(200); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        except Exception:
            self.send_response(502); self.end_headers()
ThreadingHTTPServer(("127.0.0.1", 8880), H).serve_forever()
