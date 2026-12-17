"""Live camera view with fly-brain landmark detections. http://127.0.0.1:8850/"""
import os, sys, time, threading, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2, numpy as np
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from vdog.hive.cameras import open_camera
from vdog.hive.detect import detect, annotate, DetectConfig

src = sys.argv[1] if len(sys.argv) > 1 else "serial:/dev/cu.usbmodem101"
rot = int(sys.argv[2]) if len(sys.argv) > 2 else 0
cam = open_camera(src, rotate=rot)
cfg = DetectConfig()
state = {"jpg": None, "dets": [], "fps": 0.0, "n": 0}

def loop():
    last_t, t0, n = None, time.time(), 0
    while True:
        frame, t = cam.read()
        if frame is None or t == last_t:
            time.sleep(0.03); continue
        last_t = t; n += 1
        dets = detect(frame, cfg)
        img = annotate(frame, dets, cfg)
        img = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        state.update(jpg=buf.tobytes(), n=n, fps=n / max(time.time() - t0, 1e-6),
                     dets=[{k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items()
                            if k in ("kind", "bearing_deg", "range_m", "confidence", "width_frac")} for d in dets])

PAGE = b"""<!doctype html><meta charset=utf-8><title>HiveFly camera</title>
<body style="font:18px system-ui;margin:20px;background:#fafafa;color:#111">
<h2 style="margin:0 0 10px">Dog A camera (live) with landmark detection</h2>
<img src="/stream" style="border:1px solid #999;max-width:100%"><pre id=d style="font-size:18px"></pre>
<script>setInterval(async()=>{const s=await (await fetch('/dets')).json();
document.getElementById('d').textContent='frames/s: '+s.fps.toFixed(1)+'\\n'+(s.dets.length?s.dets.map(d=>d.kind.toUpperCase()+'  bearing '+d.bearing_deg+' deg  range '+d.range_m+' m  confidence '+d.confidence).join('\\n'):'no green (exit) or red (extinguisher) landmark in view')},400)</script>"""

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/dets":
            b = json.dumps({"fps": state["fps"], "dets": state["dets"]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b)
        elif self.path == "/stream":
            self.send_response(200); self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f"); self.end_headers()
            last = -1
            try:
                while True:
                    if state["n"] != last and state["jpg"]:
                        last = state["n"]; j = state["jpg"]
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(j) + j + b"\r\n")
                    time.sleep(0.05)
            except Exception: pass
        else:
            self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(PAGE)

threading.Thread(target=loop, daemon=True).start()
ThreadingHTTPServer(("127.0.0.1", 8850), H).serve_forever()
