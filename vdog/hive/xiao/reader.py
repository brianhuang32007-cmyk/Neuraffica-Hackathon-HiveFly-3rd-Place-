"""Frame reader for the HiveCam XIAO ESP32S3 Sense firmware.

    cam = XiaoCamera("http://192.168.4.1")          # MJPEG via :81/stream (default)
    cam = XiaoCamera("http://192.168.4.1/capture")  # poll single JPEGs
    cam = XiaoCamera("/dev/cu.usbmodem1101")        # USB serial frame mode
    frame, t = cam.read()   # (BGR ndarray or None, unix time of the frame); never blocks long
    cam.close()

CLI:
    python -m vdog.hive.xiao.reader --url http://IP --save results/hive/xiao/frames/ --seconds 10
"""

from __future__ import annotations

import argparse
import os
import struct
import threading
import time
from urllib.parse import urlparse

import cv2
import numpy as np
import requests

ROBOT_PORT = os.environ.get("HIVEFLY_ROBOT_PORT", "")  # the Bittle dog's serial port: never open
MAGIC = b"HCAM"
MAX_FRAME = 512 * 1024


def _decode(jpg: bytes):
    if not jpg:
        return None
    arr = np.frombuffer(jpg, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


class XiaoCamera:
    """Threaded reader. `source` is an http URL or a serial device path.

    HTTP: "http://IP" or "http://IP:81/stream" -> MJPEG stream; ".../capture" -> polling.
    mode: "auto" | "stream" | "capture" | "serial".
    """

    def __init__(self, source: str, mode: str = "auto", poll_hz: float = 10.0,
                 timeout: float = 3.0, baud: int = 115200):
        self.source = source.strip()
        self.timeout = timeout
        self.poll_hz = poll_hz
        self.baud = baud
        if mode == "auto":
            if self.source.startswith("http"):
                mode = "capture" if self.source.rstrip("/").endswith("/capture") else "stream"
            else:
                mode = "serial"
        self.mode = mode
        self._lock = threading.Lock()
        self._frame = None
        self._jpeg = b""
        self._t = 0.0
        self._seq = 0
        self._stop = threading.Event()
        self.n_frames = 0
        self.last_error = ""
        target = {"stream": self._run_stream, "capture": self._run_capture,
                  "serial": self._run_serial}[mode]
        self._thread = threading.Thread(target=target, name="xiao-reader", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ public
    def read(self):
        """Latest frame: (bgr ndarray | None, t). t is 0.0 if no frame yet."""
        with self._lock:
            return self._frame, self._t

    def read_jpeg(self):
        with self._lock:
            return self._jpeg, self._t, self._seq

    def status(self) -> dict:
        """GET /status from the board (HTTP modes only)."""
        try:
            return requests.get(self._base() + "/status", timeout=self.timeout).json()
        except Exception as e:  # noqa: BLE001
            return {"error": str(e)}

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2.0)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    # ------------------------------------------------------------ internals
    def _base(self) -> str:
        u = urlparse(self.source)
        port = f":{u.port}" if u.port and u.port != 81 else ""  # :81 is stream-only
        return f"{u.scheme}://{u.hostname}{port}"  # port 80 control server

    def _stream_url(self) -> str:
        u = urlparse(self.source)
        if u.path.rstrip("/").endswith("/stream"):
            return self.source
        return f"{u.scheme}://{u.hostname}:{u.port or 81}/stream"

    def _publish(self, jpg: bytes):
        img = _decode(jpg)
        if img is None:
            return
        with self._lock:
            self._frame = img
            self._jpeg = jpg
            self._t = time.time()
            self._seq += 1
        self.n_frames += 1

    def _run_stream(self):
        url = self._stream_url()
        while not self._stop.is_set():
            try:
                with requests.get(url, stream=True, timeout=(self.timeout, self.timeout)) as r:
                    r.raise_for_status()
                    buf = b""
                    for chunk in r.iter_content(chunk_size=8192):
                        if self._stop.is_set():
                            return
                        buf += chunk
                        # extract complete JPEGs by SOI/EOI markers
                        while True:
                            a = buf.find(b"\xff\xd8")
                            if a < 0:
                                buf = buf[-1:]
                                break
                            b = buf.find(b"\xff\xd9", a + 2)
                            if b < 0:
                                buf = buf[a:]
                                if len(buf) > MAX_FRAME:
                                    buf = b""
                                break
                            self._publish(buf[a:b + 2])
                            buf = buf[b + 2:]
            except Exception as e:  # noqa: BLE001
                self.last_error = f"stream: {e}"
                self._stop.wait(1.0)

    def _run_capture(self):
        url = self.source if self.source.rstrip("/").endswith("/capture") else self._base() + "/capture"
        period = 1.0 / max(self.poll_hz, 0.1)
        sess = requests.Session()
        while not self._stop.is_set():
            t0 = time.time()
            try:
                r = sess.get(url, timeout=self.timeout)
                if r.status_code == 200:
                    self._publish(r.content)
                else:
                    self.last_error = f"capture: HTTP {r.status_code}"
            except Exception as e:  # noqa: BLE001
                self.last_error = f"capture: {e}"
                self._stop.wait(1.0)
            self._stop.wait(max(0.0, period - (time.time() - t0)))

    def _run_serial(self):
        import serial  # pyserial

        if os.path.realpath(self.source) == os.path.realpath(ROBOT_PORT):
            self.last_error = "refusing to open the robot dog port"
            return
        while not self._stop.is_set():
            try:
                with serial.Serial(self.source, self.baud, timeout=0.5) as ser:
                    ser.write(b"\nMODE SERIAL\n")
                    buf = b""
                    while not self._stop.is_set():
                        data = ser.read(ser.in_waiting or 1)
                        if not data:
                            continue
                        buf += data
                        while True:
                            i = buf.find(MAGIC)
                            if i < 0:
                                buf = buf[-3:]
                                break
                            if len(buf) < i + 8:
                                buf = buf[i:]
                                break
                            (n,) = struct.unpack("<I", buf[i + 4:i + 8])
                            if n == 0 or n > MAX_FRAME:
                                buf = buf[i + 4:]
                                continue
                            if len(buf) < i + 8 + n:
                                buf = buf[i:]
                                break
                            self._publish(buf[i + 8:i + 8 + n])
                            buf = buf[i + 8 + n:]
                    try:
                        ser.write(b"\nMODE TEXT\n")
                    except Exception:  # noqa: BLE001
                        pass
            except Exception as e:  # noqa: BLE001
                self.last_error = f"serial: {e}"
                self._stop.wait(1.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read frames from a HiveCam XIAO")
    ap.add_argument("--url", help="http://IP, http://IP:81/stream, http://IP/capture")
    ap.add_argument("--serial", help="USB serial port of the XIAO (frame mode)")
    ap.add_argument("--mode", default="auto", choices=["auto", "stream", "capture", "serial"])
    ap.add_argument("--save", help="directory to save JPEGs into")
    ap.add_argument("--save-every", type=int, default=1, help="save every Nth new frame")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--show", action="store_true", help="show an OpenCV window")
    a = ap.parse_args(argv)
    src = a.url or a.serial
    if not src:
        ap.error("give --url or --serial")
    cam = XiaoCamera(src, mode=a.mode)
    if a.save:
        os.makedirs(a.save, exist_ok=True)
    if cam.mode in ("stream", "capture"):
        print("status:", cam.status())
    t_end = time.time() + a.seconds
    last_seq, saved, first_t, shape = 0, 0, None, None
    try:
        while time.time() < t_end:
            jpg, t, seq = cam.read_jpeg()
            if seq != last_seq:
                if first_t is None:
                    first_t = t
                if a.save and seq % a.save_every == 0:
                    with open(os.path.join(a.save, f"frame_{seq:05d}.jpg"), "wb") as f:
                        f.write(jpg)
                    saved += 1
                frame, _ = cam.read()
                if frame is not None:
                    shape = frame.shape
                    if a.show:
                        cv2.imshow("hivecam", frame)
                        cv2.waitKey(1)
                last_seq = seq
            time.sleep(0.01)
    finally:
        cam.close()
    dur = (time.time() - first_t) if first_t else 0.0
    fps = cam.n_frames / dur if dur > 0 else 0.0
    print(f"frames={cam.n_frames} saved={saved} fps={fps:.1f} shape={shape} "
          f"mode={cam.mode} last_error={cam.last_error or '-'}")
    return 0 if cam.n_frames else 1


if __name__ == "__main__":
    raise SystemExit(main())
