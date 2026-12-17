"""Serve this Mac's camera as JPEG snapshots: http://127.0.0.1:8855/capture (dog B's eye)."""
import threading, time
import cv2
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
state = {"jpg": None, "t": 0.0, "n": 0}
def loop():
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    while True:
        ok, f = cap.read()
        if not ok:
            time.sleep(0.2); continue
        f = cv2.resize(f, (320, 240))
        ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            state.update(jpg=buf.tobytes(), t=time.time(), n=state["n"] + 1)
        time.sleep(0.08)
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        j = state["jpg"]
        if self.path.startswith("/status"):
            b = ('{"frames": %d, "age_s": %.2f}' % (state["n"], time.time() - state["t"])).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b); return
        if j is None:
            self.send_response(503); self.end_headers(); return
        self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Content-Length", str(len(j))); self.end_headers(); self.wfile.write(j)
threading.Thread(target=loop, daemon=True).start()
ThreadingHTTPServer(("127.0.0.1", 8855), H).serve_forever()
