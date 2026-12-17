"""Printable landmark sheets (A4, 150 dpi) and synthetic camera frames for the detector.

    PYTHONPATH=. .venv/bin/python scripts/make_landmark_images.py

room/print/exit_sign.png      A4 landscape, full-bleed green, white EXIT (real green width
                              ~0.297 m, printer margins make it ~0.29: pass --exit-w if measured)
room/print/extinguisher.png   A4 portrait, a 150 mm wide solid red panel with a white
                              extinguisher glyph (--ext-w 0.15)
room/print/test_frames/*.jpg  synthetic 320x240 views from the mock camera
"""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DPI = 150
MM = DPI / 25.4


def exit_sign() -> np.ndarray:
    w, h = int(297 * MM), int(210 * MM)
    img = np.full((h, w, 3), (40, 170, 30), np.uint8)  # BGR green
    txt, font, scale, th = "EXIT", cv2.FONT_HERSHEY_DUPLEX, 9.0, 28
    (tw, tht), _ = cv2.getTextSize(txt, font, scale, th)
    cv2.putText(img, txt, ((w - tw) // 2, (h + tht) // 2), font, scale, (255, 255, 255), th, cv2.LINE_AA)
    return img


def extinguisher() -> np.ndarray:
    w, h = int(210 * MM), int(297 * MM)
    img = np.full((h, w, 3), 255, np.uint8)
    pw = int(150 * MM)
    x0 = (w - pw) // 2
    y0, y1 = int(20 * MM), h - int(20 * MM)
    cv2.rectangle(img, (x0, y0), (x0 + pw, y1), (30, 30, 200), -1)  # BGR red
    white = (255, 255, 255)
    cx = w // 2
    bw, by0, by1 = int(50 * MM), int(95 * MM), int(240 * MM)
    cv2.rectangle(img, (cx - bw // 2, by0), (cx + bw // 2, by1), white, -1)  # body
    cv2.circle(img, (cx, by0), bw // 2, white, -1)  # rounded top
    cv2.rectangle(img, (cx - int(8 * MM), by0 - int(40 * MM)), (cx + int(8 * MM), by0 - int(15 * MM)), white, -1)  # valve
    cv2.rectangle(img, (cx - int(30 * MM), by0 - int(45 * MM)), (cx + int(10 * MM), by0 - int(38 * MM)), white, -1)  # handle
    pts = np.array([[cx + int(8 * MM), by0 - int(35 * MM)], [cx + int(40 * MM), by0 - int(30 * MM)],
                    [cx + int(45 * MM), by0 + int(60 * MM)]], np.int32)
    cv2.polylines(img, [pts], False, white, int(6 * MM))  # hose
    return img


def main() -> int:
    out = "room/print"
    os.makedirs(os.path.join(out, "test_frames"), exist_ok=True)
    cv2.imwrite(os.path.join(out, "exit_sign.png"), exit_sign())
    cv2.imwrite(os.path.join(out, "extinguisher.png"), extinguisher())
    from vdog.hive.cameras import MockCamera

    lms = [{"kind": "exit", "x": 2.0, "y": 3.0}, {"kind": "extinguisher", "x": 1.4, "y": 2.2}]
    cam = MockCamera(lambda: (1, 1, 90), lms, seed=1)
    for name, pose in {"both": (1.6, 1.0, 90), "exit_left": (2.5, 1.5, 100), "exit_close": (2.0, 2.2, 90),
                       "empty": (1.0, 1.0, -90)}.items():
        cv2.imwrite(os.path.join(out, "test_frames", f"{name}.jpg"), cam.render(*pose))
    print(f"wrote {out}/exit_sign.png, {out}/extinguisher.png, {out}/test_frames/*.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
