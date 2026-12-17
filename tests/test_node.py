"""HiveFly node: detector, odometry, and a 15 s end-to-end mock run against a fake hive."""

from __future__ import annotations

import json
import math
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from vdog.hive import detect as D  # noqa: E402
from vdog.hive.odometry import Odometry  # noqa: E402


def _frame(W=320, H=240):
    f = np.zeros((H, W, 3), np.uint8)
    f[:] = (128, 128, 128)
    return f


def test_detector_bearing_and_range():
    import cv2

    W = 320
    focal = (W / 2) / math.tan(math.radians(30))
    f = _frame()
    # green 40 px wide, centred at x=80 (left of centre): exit at 0.30*focal/40 m
    cv2.rectangle(f, (60, 80), (99, 110), (40, 170, 30), -1)
    # red 30 px wide centred at x=250 (right)
    cv2.rectangle(f, (235, 90), (264, 130), (30, 30, 200), -1)
    dets = {d["kind"]: d for d in D.detect(f)}
    assert set(dets) == {"exit", "extinguisher"}
    e, x = dets["exit"], dets["extinguisher"]
    assert abs(e["bearing_deg"] - math.degrees(math.atan2(160 - 80, focal))) < 1.5
    assert e["bearing_deg"] > 0 and x["bearing_deg"] < 0  # + = left
    assert abs(e["range_m"] - 0.30 * focal / 40) < 0.15
    assert abs(x["range_m"] - 0.15 * focal / 30) < 0.15


def test_detector_ignores_grey_and_specks():
    rng = np.random.default_rng(0)
    f = np.clip(_frame().astype(int) + rng.integers(-20, 20, (240, 320, 3)), 0, 255).astype(np.uint8)
    f[50:52, 50:52] = (0, 0, 255)  # a 2x2 red speck
    f[100:103, 200:203] = (0, 255, 0)
    assert D.detect(f) == []


def test_mock_camera_frames_detect():
    from vdog.hive.cameras import MockCamera

    cam = MockCamera(lambda: (0, 0, 0), [{"kind": "exit", "x": 2.0, "y": 3.0}], seed=0)
    dets = D.detect(cam.render(2.0, 1.5, 90.0))  # 1.5 m straight ahead
    assert dets and dets[0]["kind"] == "exit"
    assert abs(dets[0]["bearing_deg"]) < 3 and abs(dets[0]["range_m"] - 1.5) < 0.2


def test_odometry_square():
    o = Odometry(2.0, 2.0, 0.0)
    h = 0.0
    for _ in range(4):
        for _ in range(100):  # 10 s of wkF at 0.1 m/s = 1 m
            o.step("wkF", 0.1, h)
        for _ in range(20):  # 2 s of vtL at 45 deg/s = 90 deg
            o.step("vtL", 0.1, None)
        h = o.heading_deg
    assert math.hypot(o.x - 2.0, o.y - 2.0) < 0.15
    assert abs(((o.heading_deg + 180) % 360) - 180) < 3


class FakeHive:
    def __init__(self):
        self.poses, self.sightings, self.pushed = [], [], []

    def pose(self, **kw):
        self.poses.append(kw)

    def sighting(self, **kw):
        self.sightings.append(kw)

    def push_synapses(self, **kw):
        self.pushed.append(kw)

    def pull_synapses(self):
        return []


def test_node_end_to_end_mock(tmp_path):
    from vdog.hive import node

    lm = {"kind": "exit", "x": 1.0, "y": 2.4}
    layout = {"width_m": 6.0, "depth_m": 5.0, "boxes": [],
              "starts": {"A": {"x": 1.0, "y": 1.0, "heading_deg": 90}}, "landmarks": [lm]}
    lp = tmp_path / "layout.json"
    lp.write_text(json.dumps(layout))
    hive, res = FakeHive(), {}
    code = node.main(["--dog", "A", "--mock", "--camera", "mock", "--duration", "15", "--quiet",
                      "--layout", str(lp), "--gaits", str(tmp_path / "none.json"),
                      "--trace-dir", str(tmp_path), "--memory", "frozen"], client=hive, result=res)
    assert code == 0
    assert len(hive.poses) >= 50  # 5 Hz for 15 s
    errs = [math.hypot(s["x"] - lm["x"], s["y"] - lm["y"]) for s in hive.sightings if s["kind"] == "exit"]
    print("sightings", hive.sightings, "stats", res.get("stats"))
    assert errs and min(errs) < 0.7
    assert res["mock_robot"].skill == "rest"  # always rests on exit
    # frozen mushroom-body memory: one delta pushed for the confirmed exit, only |dw| >= 1e-2
    assert res["memory"]["errors"] == 0
    if res["stats"]["confirmed"]:
        assert hive.pushed and hive.pushed[0]["label"] == "exit"
        assert all(abs(w) >= 1e-2 for w in hive.pushed[0]["dw"])
    assert os.path.exists(res["trace"])


def test_mirror_flips_bearing_and_rotate():
    import cv2

    from vdog.hive.cameras import orient

    f = _frame()
    cv2.rectangle(f, (60, 80), (99, 110), (40, 170, 30), -1)
    b = D.detect(f)[0]["bearing_deg"]
    assert b > 0 and D.detect(orient(f, 0, True))[0]["bearing_deg"] < 0
    assert orient(f, 90).shape[:2] == (320, 240)


def test_poster_keeps_sightings_and_latest_pose():
    import time

    from vdog.hive.node import Poster

    class Flaky:
        ok = False

        def __init__(self):
            self.got = {"pose": [], "sighting": []}
            self.up = False

        def pose(self, **kw):
            self.ok = self.up
            if self.up:
                self.got["pose"].append(kw)
                return {}
            return None

        def sighting(self, **kw):
            self.ok = self.up
            if self.up:
                self.got["sighting"].append(kw)
                return {}
            return None

    c = Flaky()
    p = Poster(c)
    for i in range(300):
        p.call("pose", {"i": i})
    for i in range(5):
        p.call("sighting", {"i": i})
    time.sleep(0.8)  # hive down: nothing gets through, nothing is lost
    assert p.pending == 5
    c.up = True
    time.sleep(1.5)
    p.close()
    assert [s["i"] for s in c.got["sighting"]] == [0, 1, 2, 3, 4]
    assert c.got["pose"] and c.got["pose"][-1]["i"] == 299 and len(c.got["pose"]) < 5


def test_refuses_to_walk_without_layout(tmp_path):
    from vdog.hive import node

    # returns before any transport is opened (the port path does not exist anyway)
    code = node.main(["--port", "/dev/nonexistent-test-port", "--i-have-space", "--camera", "none",
                      "--hive", "none", "--layout", str(tmp_path / "missing.json")])
    assert code == 2
