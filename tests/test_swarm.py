"""Swarm: Dog A (scout, camera) finds an EXIT; Dog B (follower, no camera) is sent there by the
Hive's /assign and walks to it with its own fly pursuit circuit. Private Hive on a free port,
two MOCK dogs (never a real serial port or Bluetooth)."""
from __future__ import annotations

import json
import math
import os
import socket
import threading
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pytest  # noqa: E402
import requests  # noqa: E402

from vdog.hive import node  # noqa: E402
from vdog.hive.client import HiveClient  # noqa: E402
from vdog.hive.server import HiveState, create_app  # noqa: E402

EXIT = (0.8, 2.95)
LAYOUT = {"width_m": 4.0, "depth_m": 3.0, "boxes": [],
          "starts": {"A": {"x": 0.8, "y": 0.5, "heading_deg": 90}, "B": {"x": 3.2, "y": 0.5, "heading_deg": 90}},
          "landmarks": [{"kind": "exit", "x": EXIT[0], "y": EXIT[1]}]}
# a brisk mock gait table (sim body and odometry both use it), so the run fits in ~25 s
GAITS = {"wkF": [0.3, 0], "crF": [0.15, 0], "wkL": [0.22, 40], "wkR": [0.22, -40],
         "vtL": [0, 90], "vtR": [0, -90], "bkF": [-0.15, 0]}


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture()
def hive(tmp_path):
    import uvicorn

    lay = tmp_path / "layout.json"
    lay.write_text(json.dumps(LAYOUT))
    app = create_app(str(lay), str(tmp_path / "hive_state.json"))
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            requests.get(url + "/state", timeout=0.2)
            break
        except Exception:
            time.sleep(0.05)
    yield url, app, tmp_path
    srv.should_exit = True
    th.join(timeout=5)


def test_assign_visit_frame_api(hive):
    url, app, _ = hive
    a, b = HiveClient(url, "A"), HiveClient(url, "B")
    assert b.pose(3.2, 0.5, 90, role="follower")["ok"]
    assert b.assign()["kind"] == "explore"  # nothing known yet
    a.sighting("exit", 0.8, 2.9, confidence=0.9)
    a.sighting("extinguisher", 3.0, 2.9, confidence=0.9)
    b.sighting("extinguisher", 3.5, 0.2, confidence=0.9)  # B's own: not preferred
    t = b.assign()
    assert t["kind"] == "landmark" and t["landmark"]["first_dog"] == "A"
    assert t["path"][0] == [3.2, 0.5] and math.dist(t["path"][-1], t["goal"]) < 1e-6
    assert b.visit(t["landmark"]["id"])["ok"]
    t2 = b.assign()
    assert t2["kind"] == "landmark" and t2["landmark"]["id"] != t["landmark"]["id"]
    st = b.state()
    assert st["dogs"]["B"]["role"] == "follower"
    assert any(lm["visited_by"] == ["B"] for lm in st["landmarks"])
    assert requests.get(url + "/frame.jpg", params={"dog": "A"}).status_code == 404
    jpg = b"\xff\xd8\xff\xe0fakejpeg\xff\xd9"
    assert a.post_frame(jpg)["ok"]
    r = requests.get(url + "/frame.jpg", params={"dog": "A"})
    assert r.status_code == 200 and r.content == jpg and r.headers["content-type"] == "image/jpeg"


def test_follower_reaches_landmark_seen_only_by_scout(hive):
    url, app, tmp = hive
    gaits = tmp / "gaits.json"
    gaits.write_text(json.dumps(GAITS))
    common = ["--mock", "--hive", url, "--layout", str(tmp / "layout.json"), "--gaits", str(gaits),
              "--duration", "25", "--quiet", "--memory", "none", "--trace-dir", str(tmp / "trace"),
              "--min-gait-s", "0.6", "--explore-s", "0", "--pose-heading", "gyro"]
    res = {"A": {}, "B": {}}
    argv = {"A": ["--dog", "A", "--camera", "mock"] + common,
            "B": ["--dog", "B", "--camera", "none", "--role", "follower"] + common}
    ths = [threading.Thread(target=node.main, args=(argv[d],), kwargs={"result": res[d]}, daemon=True)
           for d in ("A", "B")]
    for t in ths:
        t.start()
    for t in ths:
        t.join(60)
    st = requests.get(url + "/state", timeout=2).json()
    exits = [lm for lm in st["landmarks"] if lm["kind"] == "exit"]
    assert exits, st["landmarks"]
    lm = exits[0]
    assert lm["dogs"] == ["A"], lm           # only the scout ever saw it (B has no camera)
    assert "B" in lm["visited_by"], lm       # ... and the follower got there
    # TRUE position of the follower's body when it reported the visit (it then walks on to explore)
    reached = [r for r in res["B"]["stats"].get("reached", []) if r["id"] == lm["id"]]
    assert reached, res["B"]["stats"]
    assert math.dist(reached[0]["true"], (lm["x"], lm["y"])) < 0.6, (reached, lm)
    assert st["dogs"]["B"]["role"] == "follower" and st["dogs"]["A"]["role"] == "scout"
    assert res["B"]["stats"].get("visits", 0) >= 1
    r = requests.get(url + "/frame.jpg", params={"dog": "A"}, timeout=2)
    assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"  # the scout's live picture
