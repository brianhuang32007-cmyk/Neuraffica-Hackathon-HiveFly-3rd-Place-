"""Camera-only obstacle avoidance: ObstacleSense, FlyAvoider, and a mock-robot node run."""

from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

from vdog.hive.obstacle import FlyAvoider, ObstacleSense, ThresholdAvoider  # noqa: E402


def serve(fn):
    """fn(elapsed_s) -> dict reading (or None: 500)."""
    t0 = time.time()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            r = fn(time.time() - t0)
            if r is None:
                self.send_response(500)
                self.end_headers()
                return
            b = json.dumps(r).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def reading(l=None, c=None, r=None, age=0.05):
    v = [x for x in (l, c, r) if x is not None]
    return {"t": time.time() - age, "age_s": age, "left_m": l, "centre_m": c, "right_m": r,
            "min_m": min(v) if v else None, "ok": True}


def test_sense_fresh_stale_down():
    srv, url = serve(lambda t: reading(1.0, 2.0, 2.0))
    s = ObstacleSense(url)
    time.sleep(0.4)
    assert s.latest()["left_m"] == 1.0
    s.close(); srv.shutdown()
    srv2, url2 = serve(lambda t: reading(1.0, 2.0, 2.0, age=3.0))  # stale reading
    s2 = ObstacleSense(url2)
    time.sleep(0.4)
    assert s2.latest() is None
    s2.close(); srv2.shutdown()
    s3 = ObstacleSense("http://127.0.0.1:9")  # down
    t0 = time.monotonic()
    assert s3.latest() is None and time.monotonic() - t0 < 0.05  # never blocks
    time.sleep(0.4)
    assert s3.latest() is None
    s3.close()
    # goes stale after the service stops answering
    state = {"up": True}
    srv4, url4 = serve(lambda t: reading(0.8, None, None) if state["up"] else None)
    s4 = ObstacleSense(url4)
    time.sleep(0.4)
    assert s4.latest() is not None
    state["up"] = False
    time.sleep(1.9)
    assert s4.latest() is None
    s4.close(); srv4.shutdown()


def _approach(av, side, speed=0.3, hz=4.0):
    d = 2.0
    while d > 0.2:
        r = {"left": 2.6, "centre": 2.6, "right": 2.6}
        r[side] = d
        act = av.step(reading(r["left"], r["centre"], r["right"]), 1 / hz)
        if act:
            return d, act
        d -= speed / hz
    return None, None


def test_fly_avoider_turns_away_and_ignores_clear_view():
    for side, away in (("left", "right"), ("right", "left")):
        d, act = _approach(FlyAvoider(), side)
        assert act is not None and act["action"] == "avoid", side
        assert act["turn"] == away and d >= 0.3, (side, d, act)
    av = FlyAvoider()
    for _ in range(40):
        assert av.step(reading(2.5, 2.8, 2.6), 0.25) is None
        assert av.step(None, 0.25) is None


def test_threshold_avoider():
    d, act = _approach(ThresholdAvoider(), "left")
    assert act["turn"] == "right" and 0.3 <= d < 0.45


def test_node_mock_avoids(tmp_path, capsys):
    from vdog.hive import node

    srv, url = serve(lambda t: reading(0.3, 0.5, 1.5) if t > 5 else reading(None, None, None))
    lay = {"width_m": 6.0, "depth_m": 5.0, "boxes": [], "starts": {"A": {"x": 3.0, "y": 1.0, "heading_deg": 90}}}
    lp = tmp_path / "layout.json"
    lp.write_text(json.dumps(lay))
    res = {}
    code = node.main(["--dog", "A", "--mock", "--camera", "mock", "--duration", "10", "--hive", "none",
                      "--layout", str(lp), "--gaits", str(tmp_path / "none.json"), "--trace-dir", str(tmp_path),
                      "--memory", "frozen", "--obstacle-url", url, "--avoider", "fly"], result=res)
    srv.shutdown()
    out = capsys.readouterr().out
    assert code == 0
    assert "AVOID turn right" in out, out[-2000:]
    sent = [r for r in res["mock_robot"].log if isinstance(r, str)] if hasattr(res["mock_robot"], "log") else None
    recs = [json.loads(x) for x in open(res["trace"])]
    assert any("avoid" in r for r in recs)
    gaits = [r["sent"] for r in recs]
    i = gaits.index("bkF")
    assert "vtR" in gaits[i:], gaits[i:i + 40]
    assert res["mock_robot"].skill == "rest"
