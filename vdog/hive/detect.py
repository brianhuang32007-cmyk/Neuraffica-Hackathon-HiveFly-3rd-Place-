"""Landmarks by colour: EXIT sign = saturated green patch, fire EXTINGUISHER = saturated red patch.

    detect(frame_bgr, cfg) -> [{"kind", "bearing_deg", "width_frac", "range_m", "confidence",
                                "box": [x0, y0, x1, y1], "clipped"}]

Bearing from the patch centre's pixel column and the horizontal field of view (+ = left, the
dog-follow / fly-pursuit convention). Range from the apparent width and the printed sheet's real
width (pinhole camera). Live tuning (no GUI, annotated JPEGs to results/hive/detect/):

    PYTHONPATH=. .venv/bin/python -m vdog.hive.detect --camera webcam --show
    PYTHONPATH=. .venv/bin/python -m vdog.hive.detect --camera http://192.168.4.1:81/stream --show \
        --green-h 40,90 --red-h 0,10,170,180 --s-min 110 --v-min 60
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

KINDS = ("exit", "extinguisher")


@dataclass
class DetectConfig:
    fov_deg: float = 60.0  # horizontal field of view
    green_h: tuple[int, int] = (40, 90)  # OpenCV hue 0..179
    red_h: tuple[int, int, int, int] = (0, 10, 170, 179)  # red wraps: two ranges
    s_min: int = 110
    v_min: int = 60
    min_area_frac: float = 0.0006  # patch area / frame area
    min_px: int = 60
    min_fill: float = 0.45  # patch area / bounding box area
    aspect_min: float = 0.2  # w / h
    aspect_max: float = 5.0
    real_w: dict = field(default_factory=lambda: {"exit": 0.30, "extinguisher": 0.15})
    max_per_kind: int = 2


def add_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("landmark colours (OpenCV HSV: H 0..179, S/V 0..255)")
    g.add_argument("--fov", type=float, default=60.0, help="camera horizontal field of view, deg")
    g.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0,
                   help="turn every camera image clockwise by this much first (XIAO on the dog: 90)")
    g.add_argument("--mirror", action="store_true", help="flip the image left-right (flips the bearing sign)")
    g.add_argument("--green-h", default="40,90", help="EXIT green hue range lo,hi")
    g.add_argument("--red-h", default="0,10,170,179", help="extinguisher red hue: lo1,hi1,lo2,hi2")
    g.add_argument("--s-min", type=int, default=110, help="minimum saturation")
    g.add_argument("--v-min", type=int, default=60, help="minimum brightness")
    g.add_argument("--min-area", type=float, default=0.0006, help="min patch area, share of frame")
    g.add_argument("--min-fill", type=float, default=0.45, help="min patch fill of its box")
    g.add_argument("--exit-w", type=float, default=0.30, help="real width of the exit sign, m")
    g.add_argument("--ext-w", type=float, default=0.15, help="real width of the extinguisher sheet, m")


def config_from_args(a) -> DetectConfig:
    gh = [int(v) for v in a.green_h.split(",")]
    rh = [int(v) for v in a.red_h.split(",")]
    if len(rh) == 2:
        rh = rh + [rh[0], rh[1]]
    return DetectConfig(
        fov_deg=a.fov, green_h=(gh[0], gh[1]), red_h=tuple(rh[:4]), s_min=a.s_min, v_min=a.v_min,
        min_area_frac=a.min_area, min_fill=a.min_fill,
        real_w={"exit": a.exit_w, "extinguisher": a.ext_w},
    )


def masks(frame: np.ndarray, cfg: DetectConfig) -> dict[str, np.ndarray]:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lo_sv = (cfg.s_min, cfg.v_min)
    g = cv2.inRange(hsv, (cfg.green_h[0], *lo_sv), (cfg.green_h[1], 255, 255))
    r1 = cv2.inRange(hsv, (cfg.red_h[0], *lo_sv), (cfg.red_h[1], 255, 255))
    r2 = cv2.inRange(hsv, (cfg.red_h[2], *lo_sv), (cfg.red_h[3], 255, 255))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    out = {}
    for kind, m in (("exit", g), ("extinguisher", r1 | r2)):
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)  # drop speckle
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)  # join across letters/glyph
        out[kind] = m
    return out


def detect(frame: np.ndarray | None, cfg: DetectConfig | None = None) -> list[dict]:
    if frame is None:
        return []
    cfg = cfg or DetectConfig()
    H, W = frame.shape[:2]
    focal = (W / 2) / math.tan(math.radians(cfg.fov_deg / 2))
    min_area = max(cfg.min_px, cfg.min_area_frac * W * H)
    found = []
    for kind, m in masks(frame, cfg).items():
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands = []
        for c in cnts:
            area = cv2.contourArea(c)
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            fill = area / float(w * h)
            aspect = w / float(h)
            if fill < cfg.min_fill or not (cfg.aspect_min <= aspect <= cfg.aspect_max):
                continue
            clipped = x <= 1 or x + w >= W - 1
            xc = x + w / 2.0
            bearing = math.degrees(math.atan2(W / 2.0 - xc, focal))
            rng = cfg.real_w[kind] * focal / max(1.0, float(w))
            conf = 0.5 * min(1.0, fill) + 0.5 * min(1.0, area / (15.0 * min_area))
            if clipped:
                conf *= 0.6
            cands.append({
                "kind": kind, "bearing_deg": round(bearing, 2), "width_frac": round(w / W, 4),
                "range_m": round(rng, 3), "confidence": round(conf, 3),
                "box": [int(x), int(y), int(x + w), int(y + h)], "clipped": bool(clipped),
                "area": int(area),
            })
        cands.sort(key=lambda d: -d["area"])
        found.extend(cands[: cfg.max_per_kind])
    found.sort(key=lambda d: -d["confidence"])
    return found


def annotate(frame: np.ndarray, dets: list[dict], cfg: DetectConfig | None = None) -> np.ndarray:
    out = frame.copy()
    for d in dets:
        x0, y0, x1, y1 = d["box"]
        col = (0, 255, 0) if d["kind"] == "exit" else (0, 0, 255)
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 0, 255), 2)
        txt = f"{d['kind']} {d['bearing_deg']:+.0f}deg {d['range_m']:.2f}m c{d['confidence']:.2f}"
        cv2.putText(out, txt, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="vdog.hive.detect", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="webcam",
                   help="webcam | webcam:N | http://IP:81/stream | http://IP/capture | serial:/dev/cu.usbmodemXXX | image.jpg")
    p.add_argument("--show", action="store_true", help="save annotated JPEGs + mask to results/hive/detect/")
    p.add_argument("--out", default="results/hive/detect")
    p.add_argument("--every-s", type=float, default=0.5, help="save an annotated frame this often")
    p.add_argument("--duration", type=float, default=0, help="stop after S seconds (0: never)")
    add_args(p)
    a = p.parse_args(argv)
    cfg = config_from_args(a)
    os.makedirs(a.out, exist_ok=True)
    if os.path.isfile(a.camera):
        from .cameras import orient

        frame = orient(cv2.imread(a.camera), a.rotate, a.mirror)
        dets = detect(frame, cfg)
        print(dets)
        cv2.imwrite(os.path.join(a.out, "still_annot.jpg"), annotate(frame, dets, cfg))
        return 0
    from .cameras import open_camera

    cam = open_camera(a.camera, rotate=a.rotate, mirror=a.mirror)
    t0 = time.monotonic()
    nxt = 0.0
    n = 0
    try:
        while True:
            now = time.monotonic()
            if a.duration and now - t0 > a.duration:
                break
            frame, _ = cam.read()
            if frame is None:
                time.sleep(0.05)
                continue
            dets = detect(frame, cfg)
            print(f"{now - t0:6.1f}s  " + ("  ".join(
                f"{d['kind']} {d['bearing_deg']:+.1f}deg {d['range_m']:.2f}m w{d['width_frac']:.2f} c{d['confidence']:.2f}"
                for d in dets) or "nothing"), flush=True)
            if a.show and now >= nxt:
                nxt = now + a.every_s
                ms = masks(frame, cfg)
                both = cv2.merge([np.zeros_like(ms["exit"]), ms["exit"], ms["extinguisher"]])
                cv2.imwrite(os.path.join(a.out, "latest.jpg"), annotate(frame, dets, cfg))
                cv2.imwrite(os.path.join(a.out, "latest_mask.jpg"), both)
                cv2.imwrite(os.path.join(a.out, f"frame_{n:04d}.jpg"), annotate(frame, dets, cfg))
                n += 1
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
    print(f"saved {n} annotated frames to {a.out}/ (latest.jpg, latest_mask.jpg)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
