"""Frame sources with one interface: ``.read() -> (frame_bgr | None, t)`` and ``.close()``.

    mock     draws what the dog's camera would see of the layout's landmarks from a pose getter
    webcam   cv2.VideoCapture(0) (``webcam:1`` for another index), newest frame kept by a thread
    URL      http://IP:81/stream (MJPEG) or http://IP/capture (polled JPEGs), via the XIAO reader
             (vdog.hive.xiao.reader.XiaoCamera); falls back to cv2.VideoCapture / a multipart reader
    serial:/dev/cu.usbmodem101   the XIAO in USB serial frame mode (refuses the robot dog's port)
    none     never a frame

Every source returns ``t`` on the time.monotonic() clock (so the node can drop stale frames).
``rotate`` (clockwise, 0/90/180/270) and ``mirror`` (left-right flip; flips the bearing sign) are
applied to every frame.
"""

from __future__ import annotations

import math
import os
import threading
import time

import cv2
import numpy as np

# Landmarks the mock camera shows when the layout has none ("landmarks" key in layout.json:
# [{"kind": "exit", "x": .., "y": ..}, ...]). On the walls of the default 8 x 6 m room.
DEFAULT_LANDMARKS = [
    {"kind": "exit", "x": 0.6, "y": 5.95},
    {"kind": "exit", "x": 7.95, "y": 4.5},
    {"kind": "extinguisher", "x": 0.05, "y": 3.6},
    {"kind": "extinguisher", "x": 4.0, "y": 0.05},
]
SIZE_M = {"exit": (0.30, 0.21), "extinguisher": (0.15, 0.21)}  # printed sheet w, h
MOUNT_M = {"exit": 0.25, "extinguisher": 0.15}  # centre height above floor (Bittle view)
CAM_H_M = 0.08


class MockCamera:
    """``pose()`` -> (x, y, heading_deg) of the TRUE (simulated) dog."""

    def __init__(self, pose, landmarks=None, fov_deg: float = 60.0, size=(320, 240), seed: int = 0,
                 max_range_m: float = 5.0, sway_deg: float = 2.0):
        self.pose = pose
        self.landmarks = list(landmarks if landmarks is not None else DEFAULT_LANDMARKS)
        self.fov = fov_deg
        self.W, self.H = size
        self.focal = (self.W / 2) / math.tan(math.radians(fov_deg / 2))
        self.rng = np.random.default_rng(seed)
        self.max_range = max_range_m
        self.sway = sway_deg
        base = np.zeros((self.H, self.W, 3), np.uint8)
        base[: self.H // 2] = (150, 150, 150)  # wall
        base[self.H // 2:] = (95, 100, 105)  # floor
        self.base = base

    def render(self, x: float, y: float, heading_deg: float, t: float = 0.0) -> np.ndarray:
        img = self.base.copy()
        noise = self.rng.integers(-6, 7, img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        h = heading_deg + self.sway * math.sin(2 * math.pi * 1.7 * t)
        vis = []
        for lm in self.landmarks:
            dx, dy = lm["x"] - x, lm["y"] - y
            d = math.hypot(dx, dy)
            if d < 0.15 or d > self.max_range:
                continue
            b = (math.degrees(math.atan2(dy, dx)) - h + 180.0) % 360.0 - 180.0
            if abs(b) > self.fov / 2 + 10:
                continue
            vis.append((d, b, lm))
        for d, b, lm in sorted(vis, key=lambda v: -v[0]):  # far first
            w_m, h_m = SIZE_M.get(lm["kind"], (0.2, 0.2))
            xc = self.W / 2 - self.focal * math.tan(math.radians(b))
            wp = self.focal * w_m / d
            hp = self.focal * h_m / d
            yc = self.H / 2 - self.focal * (MOUNT_M.get(lm["kind"], 0.2) - CAM_H_M) / d
            x0, x1 = int(round(xc - wp / 2)), int(round(xc + wp / 2))
            y0, y1 = int(round(yc - hp / 2)), int(round(yc + hp / 2))
            if x1 < 0 or x0 >= self.W:
                continue
            col = (40, 170, 30) if lm["kind"] == "exit" else (30, 30, 200)
            cv2.rectangle(img, (x0, y0), (x1, y1), col, -1)
            if lm["kind"] == "exit" and wp > 30:
                cv2.putText(img, "EXIT", (x0 + int(wp * 0.12), int(yc + hp * 0.15)),
                            cv2.FONT_HERSHEY_SIMPLEX, wp / 90.0, (255, 255, 255), max(1, int(wp / 40)))
        return img

    def read(self):
        t = time.monotonic()
        x, y, h = self.pose()
        return self.render(x, y, h, t), t

    def close(self):
        pass


class _Threaded:
    def __init__(self):
        self.frame, self.t = None, 0.0
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.error: str | None = None
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _put(self, frame):
        with self.lock:
            self.frame, self.t = frame, time.monotonic()

    def read(self):
        with self.lock:
            return self.frame, self.t

    def close(self):
        self.stop.set()
        self.th.join(1.0)


class CvCamera(_Threaded):
    """cv2.VideoCapture on an index or a stream URL; falls back to a multipart reader for URLs."""

    def __init__(self, src):
        self.src = src
        super().__init__()

    def _run(self):
        cap = cv2.VideoCapture(self.src)
        if not cap.isOpened():
            if isinstance(self.src, str):
                return self._run_multipart()
            self.error = f"cannot open camera {self.src}"
            print(f"cameras: {self.error}", flush=True)
            return
        fails = 0
        while not self.stop.is_set():
            ok, frame = cap.read()
            if ok:
                fails = 0
                self._put(frame)
            else:
                fails += 1
                if fails > 50:
                    self.error = "camera stopped sending"
                    break
                time.sleep(0.02)
        cap.release()

    def _run_multipart(self):
        import requests

        while not self.stop.is_set():
            try:
                with requests.get(self.src, stream=True, timeout=(3, 5)) as r:
                    buf = b""
                    for chunk in r.iter_content(4096):
                        if self.stop.is_set():
                            return
                        buf += chunk
                        a = buf.find(b"\xff\xd8")
                        b = buf.find(b"\xff\xd9", a + 2) if a >= 0 else -1
                        if a >= 0 and b >= 0:
                            jpg, buf = buf[a:b + 2], buf[b + 2:]
                            f = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                            if f is not None:
                                self._put(f)
                        if len(buf) > 2_000_000:
                            buf = b""
            except Exception as e:  # noqa: BLE001
                self.error = f"stream {self.src}: {e}"
                self.stop.wait(1.0)


class CaptureCamera(_Threaded):
    """Polls a single-JPEG endpoint (ESP32-CAM ``/capture``)."""

    def __init__(self, url: str, period_s: float = 0.15):
        self.url, self.period = url, period_s
        super().__init__()

    def _run(self):
        import requests

        while not self.stop.is_set():
            try:
                r = requests.get(self.url, timeout=2)
                f = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
                if f is not None:
                    self._put(f)
            except Exception as e:  # noqa: BLE001
                self.error = f"capture {self.url}: {e}"
            self.stop.wait(self.period)


class NoCamera:
    def read(self):
        return None, time.monotonic()

    def close(self):
        pass


ROBOT_PORT = os.environ.get("HIVEFLY_ROBOT_PORT", "")  # the Bittle dog's serial port: never open as a camera
_ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def orient(frame, rotate: int = 0, mirror: bool = False):
    if frame is None:
        return None
    if rotate % 360:
        frame = cv2.rotate(frame, _ROT[rotate % 360])
    if mirror:
        frame = cv2.flip(frame, 1)
    return frame


class Oriented:
    def __init__(self, cam, rotate=0, mirror=False):
        self.cam, self.rotate, self.mirror = cam, rotate, mirror

    @property
    def error(self):
        return getattr(self.cam, "error", None)

    def read(self):
        f, t = self.cam.read()
        return orient(f, self.rotate, self.mirror), t

    def close(self):
        self.cam.close()


class XiaoSource:
    """XiaoCamera with its unix frame time converted to the monotonic clock, and its
    last_error exposed as ``error``."""

    def __init__(self, source: str, mode: str = "auto"):
        from .xiao.reader import XiaoCamera

        self.cam = XiaoCamera(source, mode=mode)

    @property
    def error(self):
        return getattr(self.cam, "last_error", "") or None

    def read(self):
        f, t = self.cam.read()
        if f is None or not t:
            return None, 0.0
        return f, time.monotonic() - (time.time() - t)

    def close(self):
        self.cam.close()


def open_camera(spec: str, pose=None, landmarks=None, fov_deg: float = 60.0, seed: int = 0,
                rotate: int = 0, mirror: bool = False):
    cam = _open(spec, pose, landmarks, fov_deg, seed)
    return Oriented(cam, rotate, mirror) if (rotate % 360 or mirror) else cam


def _open(spec, pose, landmarks, fov_deg, seed):
    spec = (spec or "none").strip()
    if spec == "none":
        return NoCamera()
    if spec == "mock":
        if pose is None:
            raise ValueError("mock camera needs a pose getter (run the node with --mock)")
        return MockCamera(pose, landmarks, fov_deg=fov_deg, seed=seed)
    if spec.startswith("webcam"):
        idx = int(spec.split(":")[1]) if ":" in spec else 0
        return CvCamera(idx)
    if spec.startswith("serial:") or spec.startswith("/dev/"):
        path = spec.split(":", 1)[1] if spec.startswith("serial:") else spec
        import os

        if os.path.realpath(path) == os.path.realpath(ROBOT_PORT):
            raise ValueError(f"{path} is the robot dog's port, not a camera")
        return XiaoSource(path, mode="serial")
    if spec.startswith("http"):
        try:
            return XiaoSource(spec)
        except ImportError:
            pass
        if spec.rstrip("/").endswith("/capture") or spec.lower().endswith(".jpg"):
            return CaptureCamera(spec)
        return CvCamera(spec)
    raise ValueError(f"unknown camera {spec!r}: mock | webcam[:N] | http://... | serial:/dev/... | none")
