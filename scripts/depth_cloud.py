#!/usr/bin/env python3
"""Live camera -> 3-D voxel map.

Fetches frames from the XIAO ESP32S3 camera (or webcam / saved frames), runs a
monocular depth network, back-projects pixels into the room frame using the dog
pose from the Hive, and merges them into a coloured 5 cm voxel map served on
http://127.0.0.1:8870/ (three.js viewer: vdog/hive/map/cloud3d.html).

Run with:  .venv-depth/bin/python scripts/depth_cloud.py --camera http://hivecam-a.local/capture
"""
import argparse
import glob
import io
import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import requests
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML = os.path.join(ROOT, "vdog", "hive", "map", "cloud3d.html")
REPLAY_GLOB = os.path.join(ROOT, "results", "hive", "xiao", "frames", "*.jpg")
OUT_DIR = os.path.join(ROOT, "results", "hive", "cloud")

METRIC_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
REL_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
LOCAL_METRIC = os.path.join(OUT_DIR, "model-metric-indoor-small")

VOX = 0.05
CAM_H = 0.12
HFOV = 60.0
STRIDE = 4
MAX_VOX = 150_000
CEIL = 2.2


# ---------------------------------------------------------------- depth model
class Depth:
    def __init__(self):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.metric = True
        self.name = METRIC_MODEL
        # weights fetched by curl into results/hive/cloud/ (HF xet download stalls on the hotspot)
        src = LOCAL_METRIC if os.path.exists(os.path.join(LOCAL_METRIC, "model.safetensors")) else METRIC_MODEL
        try:
            self.proc = AutoImageProcessor.from_pretrained(src)
            self.model = AutoModelForDepthEstimation.from_pretrained(src)
        except Exception as e:  # fall back to relative depth
            print("metric model failed:", e, "-> using relative model")
            self.metric, self.name = False, REL_MODEL
            self.proc = AutoImageProcessor.from_pretrained(REL_MODEL)
            self.model = AutoModelForDepthEstimation.from_pretrained(REL_MODEL)
        self.model = self.model.to(self.dev).eval()
        print(f"depth model {self.name} on {self.dev}", flush=True)

    @torch.no_grad()
    def __call__(self, rgb):  # rgb HxWx3 uint8 -> depth HxW metres (float32)
        h, w = rgb.shape[:2]
        inp = self.proc(images=Image.fromarray(rgb), return_tensors="pt").to(self.dev)
        pred = self.model(**inp).predicted_depth  # 1 x h' x w'
        pred = torch.nn.functional.interpolate(pred[:, None], size=(h, w), mode="bilinear",
                                               align_corners=False)[0, 0]
        d = pred.float().cpu().numpy()
        if not self.metric:
            # relative model outputs disparity; invert, then affine-map so the
            # nearest 5 % sits at ~0.3 m and the median at ~2 m (pseudo-metric).
            inv = 1.0 / np.maximum(d, 1e-3)
            p5, p50 = np.percentile(inv, 5), np.percentile(inv, 50)
            s = (2.0 - 0.3) / max(p50 - p5, 1e-6)
            d = 0.3 + (inv - p5) * s
        return d.astype(np.float32)


# ---------------------------------------------------------------- camera
class Camera:
    def __init__(self, spec):
        self.spec = spec
        self.replay = sorted(glob.glob(REPLAY_GLOB))
        self.ri = 0
        self.cap = None
        self.ok = False
        self.source = spec
        self.next_retry = 0.0
        self.sess = requests.Session()
        self.rotate = 0

    def _replay(self):
        if not self.replay:
            return None
        p = self.replay[self.ri % len(self.replay)]
        self.ri += 1
        return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)

    def _webcam(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
        ok, f = self.cap.read()
        if not ok:
            return None
        f = cv2.resize(f, (320, 240))
        return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)

    def read(self):
        f = self._read()
        if f is not None and self.rotate:
            f = cv2.rotate(f, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                               270: cv2.ROTATE_90_COUNTERCLOCKWISE}[self.rotate % 360])
        return f

    def _read(self):
        if self.spec == "replay":
            self.ok, self.source = True, "replay"
            time.sleep(0.15)
            return self._replay()
        if self.spec == "webcam":
            f = self._webcam()
            self.ok, self.source = f is not None, "webcam"
            return f if f is not None else self._replay()
        # URL camera, with automatic fallback to saved frames
        if time.time() >= self.next_retry:
            try:
                r = self.sess.get(self.spec, timeout=2.5)
                r.raise_for_status()
                arr = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
                if arr is not None:
                    self.ok, self.source = True, self.spec
                    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            except Exception as e:
                print("camera error:", e, flush=True)
            self.next_retry = time.time() + 5.0
        self.ok, self.source = False, "replay (camera offline)"
        time.sleep(0.2)
        return self._replay()


# ---------------------------------------------------------------- pose
class Pose:
    def __init__(self, hive, fixed, max_age):
        self.hive, self.fixed, self.max_age = hive, fixed, max_age
        self.start = (1.5, 0.6, 90.0)
        self.layout = {"width_m": 3.0, "depth_m": 3.0}
        self.src = "start"
        self.last_fetch = 0.0
        self.cur = self.start

    def get(self):
        if self.fixed:
            self.src = "fixed"
            return self.fixed
        if time.time() - self.last_fetch < 0.25:
            return self.cur
        self.last_fetch = time.time()
        try:
            s = requests.get(self.hive.rstrip("/") + "/state", timeout=0.8).json()
            lay = s.get("layout") or {}
            self.layout = {"width_m": lay.get("width_m", 3.0), "depth_m": lay.get("depth_m", 3.0)}
            st = (lay.get("starts") or {}).get("A")
            if st:
                self.start = (st["x"], st["y"], st["heading_deg"])
            a = (s.get("dogs") or {}).get("A")
            if a and "x" in a and (time.time() - a.get("t", time.time())) < self.max_age:
                self.cur, self.src = (a["x"], a["y"], a["heading_deg"]), "hive"
            else:
                self.cur, self.src = self.start, "start (no fresh pose)"
        except Exception:
            self.cur, self.src = self.start, "start (hive offline)"
        return self.cur


# ---------------------------------------------------------------- voxel map
class VoxelMap:
    def __init__(self):
        self.lock = threading.Lock()
        self.v = {}  # key(ix,iy,iz) -> [r_sum, g_sum, b_sum, n, version, last_frame]
        self.version = 0
        self.frame = 0

    def add(self, pts, cols):
        if len(pts) == 0:
            return
        idx = np.floor(pts / VOX).astype(np.int32)
        keys, inv = np.unique(idx, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        cnt = np.bincount(inv)
        csum = np.stack([np.bincount(inv, cols[:, c].astype(np.float64)) for c in range(3)], 1)
        with self.lock:
            self.version += 1
            self.frame += 1
            ver, fr, v = self.version, self.frame, self.v
            for k, n, cs in zip(map(tuple, keys.tolist()), cnt.tolist(), csum.tolist()):
                e = v.get(k)
                if e is None:
                    v[k] = [cs[0], cs[1], cs[2], n, ver, fr]
                else:
                    e[0] += cs[0]; e[1] += cs[1]; e[2] += cs[2]; e[3] += n
                    e[4] = ver; e[5] = fr
                    if e[3] > 4000:  # keep running mean bounded
                        f = 0.5
                        e[0] *= f; e[1] *= f; e[2] *= f; e[3] *= f
            if len(v) > MAX_VOX:
                # drop oldest + lowest-count voxels
                items = sorted(v.items(), key=lambda kv: (kv[1][5] + 3 * math.log1p(kv[1][3])))
                for k, _ in items[: len(v) - int(MAX_VOX * 0.9)]:
                    del v[k]

    def since(self, ver):
        out = []
        with self.lock:
            for (ix, iy, iz), e in self.v.items():
                if e[4] > ver:
                    n = e[3]
                    out.append([ix * 5 + 2, iy * 5 + 2, iz * 5 + 2,
                                int(e[0] / n), int(e[1] / n), int(e[2] / n)])
            return self.version, out


# ---------------------------------------------------------------- state / loop
class State:
    lock = threading.Lock()
    frame_jpg = b""
    depth_jpg = b""
    fps = 0.0
    frames = 0
    pose = (0, 0, 0)
    pose_src = ""
    infer_ms = 0.0
    last_pts = 0
    obstacle = None


def backproject(depth, rgb, pose, max_range):
    h, w = depth.shape
    fx = (w / 2) / math.tan(math.radians(HFOV / 2))
    fy = fx
    cx, cy = w / 2, h / 2
    vs, us = np.mgrid[STRIDE // 2:h:STRIDE, STRIDE // 2:w:STRIDE]
    Z = depth[vs, us]
    m = (Z > 0.1) & (Z < max_range)
    us, vs, Z = us[m], vs[m], Z[m]
    X = (us - cx) / fx * Z          # right
    Y = (vs - cy) / fy * Z          # down
    x0, y0, hd = pose
    th = math.radians(hd)
    fwd = np.array([math.cos(th), math.sin(th)])
    right = np.array([math.sin(th), -math.cos(th)])
    px = x0 + Z * fwd[0] + X * right[0]
    py = y0 + Z * fwd[1] + X * right[1]
    pz = CAM_H - Y
    keep = (pz < CEIL) & (pz > -0.15)
    pts = np.stack([px, py, pz], 1)[keep]
    cols = rgb[vs, us][keep]
    return pts, cols


OBS_ZMIN, OBS_ZMAX, OBS_RANGE, OBS_PCT, OBS_MIN_PTS = 0.03, 0.45, 3.0, 10.0, 25
SAMPLE_DIR = os.path.join(OUT_DIR, "samples")


def obstacle(depth):
    """Nearest obstacle per image third in the CAMERA frame (independent of the dog's pose):
    the OBS_PCT-th percentile forward distance of points 0.03..0.45 m above the floor and
    within 3 m; None when a third has fewer than OBS_MIN_PTS such points."""
    h, w = depth.shape
    fx = (w / 2) / math.tan(math.radians(HFOV / 2))
    cy = h / 2
    vs, us = np.mgrid[1:h:2, 1:w:2]
    Z = depth[vs, us]
    Y = (vs - cy) / fx * Z  # down
    hz = CAM_H - Y
    m = (Z > 0.1) & (Z < OBS_RANGE) & (hz > OBS_ZMIN) & (hz < OBS_ZMAX)
    out = {}
    for name, lo, hi in (("left", 0, w / 3), ("centre", w / 3, 2 * w / 3), ("right", 2 * w / 3, w)):
        z = Z[m & (us >= lo) & (us < hi)]
        out[name + "_m"] = round(float(np.percentile(z, OBS_PCT)), 3) if z.size >= OBS_MIN_PTS else None
    vals = [v for v in out.values() if v is not None]
    out["min_m"] = min(vals) if vals else None
    return out


def draw_obstacle(img, ob):
    h, w = img.shape[:2]
    for i, k in enumerate(("left_m", "centre_m", "right_m")):
        x = int(i * w / 3)
        if i:
            cv2.line(img, (x, 0), (x, h), (255, 255, 255), 1)
        v = ob.get(k)
        txt = "--" if v is None else f"{v:.2f}m"
        col = (255, 255, 255) if v is None or v >= 0.45 else (0, 0, 255)
        cv2.putText(img, txt, (x + 6, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(img, txt, (x + 6, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1)
    return img


def save_sample(rgb, d, ob, n):
    try:
        os.makedirs(SAMPLE_DIR, exist_ok=True)
        stem = os.path.join(SAMPLE_DIR, f"s{n:03d}")
        cv2.imwrite(stem + "_frame.jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        np.save(stem + "_depth.npy", d.astype(np.float16))
        with open(stem + "_obstacle.json", "w") as f:
            json.dump(ob, f)
    except Exception as e:
        print("sample save failed:", e, flush=True)


def loop(args, vm, cam, depth, pose):
    t_prev = time.time()
    period = 1.0 / args.hz
    while True:
        t0 = time.time()
        rgb = cam.read()
        if rgb is None:
            time.sleep(0.5)
            continue
        p = pose.get()
        ti = time.time()
        d = depth(rgb)
        infer = (time.time() - ti) * 1000
        pts, cols = backproject(d, rgb, p, args.max_range)
        vm.add(pts, cols)
        ok, fj = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        dn = np.clip(d / args.max_range * 255, 0, 255).astype(np.uint8)
        dc = cv2.applyColorMap(255 - dn, cv2.COLORMAP_TURBO)  # near = red, far = blue
        ob = obstacle(d)
        ob.update(t=round(time.time(), 3), ok=bool(cam.ok and ob["min_m"] is not None))
        draw_obstacle(dc, ob)
        ok2, dj = cv2.imencode(".jpg", dc, [cv2.IMWRITE_JPEG_QUALITY, 85])
        now = time.time()
        with State.lock:
            State.frame_jpg, State.depth_jpg = fj.tobytes(), dj.tobytes()
            dt = now - t_prev
            State.fps = 0.8 * State.fps + 0.2 * (1 / dt) if State.frames else 1 / dt
            State.frames += 1
            State.pose, State.pose_src = p, pose.src
            State.infer_ms, State.last_pts = infer, len(pts)
            State.obstacle = ob
        t_prev = now
        if args.samples and State.frames % 10 == 3 and State.frames // 10 < args.samples:
            save_sample(rgb, d, ob, State.frames)
        if State.frames % 20 == 1:
            print(f"frame {State.frames} fps {State.fps:.2f} infer {infer:.0f}ms pts {len(pts)} "
                  f"voxels {len(vm.v)} pose {p} ({pose.src}) cam {cam.source} "
                  f"depth p5/50/95 {np.percentile(d, [5, 50, 95]).round(2).tolist()}", flush=True)
        sl = period - (time.time() - t0)
        if sl > 0:
            time.sleep(sl)


def make_handler(vm, cam, depth, pose):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path in ("/", "/index.html", "/cloud3d.html"):
                    with open(HTML, "rb") as f:
                        self._send(f.read(), "text/html; charset=utf-8")
                elif u.path == "/cloud":
                    since = int(q.get("since", ["0"])[0])
                    ver, pts = vm.since(since)
                    self._send(json.dumps({"version": ver, "pts": pts}, separators=(",", ":")).encode(),
                               "application/json")
                elif u.path == "/frame.jpg":
                    with State.lock:
                        b = State.frame_jpg
                    self._send(b, "image/jpeg") if b else self._send(b"no frame", "text/plain", 503)
                elif u.path == "/depth.jpg":
                    with State.lock:
                        b = State.depth_jpg
                    self._send(b, "image/jpeg") if b else self._send(b"no frame", "text/plain", 503)
                elif u.path == "/obstacle":
                    with State.lock:
                        ob = dict(State.obstacle) if State.obstacle else None
                    if ob is None:
                        ob = {"t": None, "left_m": None, "centre_m": None, "right_m": None,
                              "min_m": None, "ok": False}
                    ob["age_s"] = round(time.time() - ob["t"], 3) if ob.get("t") else None
                    self._send(json.dumps(ob).encode(), "application/json")
                elif u.path == "/pose":
                    with State.lock:
                        x, y, h = State.pose
                        body = {"x": x, "y": y, "heading_deg": h, "pose_source": State.pose_src,
                                "fps": round(State.fps, 2), "frames": State.frames,
                                "infer_ms": round(State.infer_ms), "points_last_frame": State.last_pts,
                                "n_voxels": len(vm.v), "version": vm.version,
                                "model": depth.name, "metric": depth.metric, "device": depth.dev,
                                "camera_ok": cam.ok, "camera_source": cam.source,
                                "hfov_deg": HFOV, "cam_height_m": CAM_H, "voxel_m": VOX,
                                "layout": pose.layout}
                    self._send(json.dumps(body).encode(), "application/json")
                else:
                    self._send(b"not found", "text/plain", 404)
            except (BrokenPipeError, ConnectionResetError):
                pass
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default=os.environ.get("HIVECAM_URL", "http://hivecam-a.local/capture"), help="URL | webcam | replay")
    ap.add_argument("--hive", default="http://127.0.0.1:8800")
    ap.add_argument("--port", type=int, default=8870)
    ap.add_argument("--fixed-pose", default="", help="x,y,heading_deg")
    ap.add_argument("--max-range", type=float, default=4.0)
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270],
                    help="rotate frames clockwise before depth (camera mount)")
    ap.add_argument("--hz", type=float, default=4.0)
    ap.add_argument("--samples", type=int, default=8,
                    help="save this many (frame, depth, obstacle) samples to results/hive/cloud/samples")
    ap.add_argument("--pose-max-age", type=float, default=900.0,
                    help="seconds; older Hive poses are replaced by the layout start")
    args = ap.parse_args()
    fixed = tuple(float(v) for v in args.fixed_pose.split(",")) if args.fixed_pose else None
    os.makedirs(OUT_DIR, exist_ok=True)

    depth = Depth()
    cam = Camera(args.camera)
    cam.rotate = args.rotate
    pose = Pose(args.hive, fixed, args.pose_max_age)
    vm = VoxelMap()
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(vm, cam, depth, pose))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"serving http://127.0.0.1:{args.port}/", flush=True)
    loop(args, vm, cam, depth, pose)


if __name__ == "__main__":
    main()
