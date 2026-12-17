#!/usr/bin/env python3
"""Serve the HiveFly 3-D map and proxy read-only Hive endpoints (stdlib only).

    python scripts/serve_3d.py [--hive http://127.0.0.1:8800] [--port 8860]

Serves vdog/hive/map/map3d.html at / and proxies GET /state, GET /route and GET /frame.jpg to the Hive,
so the page has no CORS issues. Only GETs are forwarded; nothing is ever posted to the Hive.
"""
import argparse
import os
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "..", "vdog", "hive", "map", "map3d.html")


def make_handler(hive: str):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html", "/map3d.html"):
                try:
                    with open(PAGE, "rb") as f:
                        self._send(200, f.read(), "text/html; charset=utf-8")
                except OSError as e:
                    self._send(500, str(e).encode(), "text/plain")
                return
            if path in ("/state", "/route", "/frame.jpg"):
                try:
                    with urllib.request.urlopen(hive + self.path, timeout=2.0) as r:
                        self._send(r.status, r.read(), r.headers.get("Content-Type") or "application/json")
                except urllib.error.HTTPError as e:
                    self._send(e.code, e.read() or b"{}")
                except Exception as e:  # hive down: tell the page, don't crash
                    self._send(502, ('{"error":"hive unreachable: %s"}' % type(e).__name__).encode())
                return
            self._send(404, b'{"error":"not found"}')

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hive", default="http://127.0.0.1:8800")
    ap.add_argument("--port", type=int, default=8860)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(a.hive.rstrip("/")))
    print(f"HiveFly 3-D map: http://{a.host}:{a.port}/  (proxying {a.hive})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
