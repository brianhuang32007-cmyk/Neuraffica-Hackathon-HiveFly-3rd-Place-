"""One simulated HiveFly run, in ONE process: a real Hive server (vdog.hive.server.create_app,
uvicorn on its own port) plus 1..n real nodes (vdog.hive.node.main with --mock --camera mock),
each node on its own thread, talking to the Hive over HTTP exactly as on the robot.

    PYTHONPATH=. .venv/bin/python -m vdog.hive.sim --dogs A B --port 8821 --duration 90 \
        --layout results/hive/twodog/layout.json --pose-heading ring --brain connectome --seed 0 \
        --out results/hive/twodog/runs/x.json

The mock camera renders the TRUE (simulated) pose; the Hive map is built from each node's
odometry pose, so map error = dead-reckoning + detection error. Metrics are scored against the
layout's "landmarks" (true positions). The node runs in real time (no speed-up exists).
Never touches a real robot: --mock is forced.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import math
import threading
import time

import requests

MATCH_M = 1.0  # a Hive landmark within this of a true one (same kind) counts as finding it


def score(state: dict, truth: list[dict], match_m: float = MATCH_M) -> dict:
    """Landmarks found, mean error (m), false landmarks, explored fraction from one /state."""
    lms = state.get("landmarks", [])
    found, errs, used = [], [], set()
    for i, t in enumerate(truth):
        best, bd = None, match_m
        for lm in lms:
            if lm["kind"] != t["kind"]:
                continue
            d = math.dist((lm["x"], lm["y"]), (t["x"], t["y"]))
            if d <= bd:
                best, bd = lm, d
        if best is not None:
            found.append(i)
            errs.append(bd)
            used.add(best["id"])
    false = [lm for lm in lms
             if not any(lm["kind"] == t["kind"] and math.dist((lm["x"], lm["y"]), (t["x"], t["y"])) <= match_m
                        for t in truth)]
    return {"found": len(found), "found_idx": found,
            "mean_err_m": round(sum(errs) / len(errs), 3) if errs else None,
            "errs_m": [round(e, 3) for e in errs],
            "false": len(false), "n_landmarks": len(lms),
            "explored_frac": state.get("stats", {}).get("explored_frac")}


def _true_explored(traces: list[str], layout: dict, cell: float = 0.5, radius: float = 1.0) -> float | None:
    """Explored fraction from the TRUE simulated paths (cells within ``radius`` of any path)."""
    import numpy as np

    W, Dp = layout.get("width_m", 8.0), layout.get("depth_m", 6.0)
    nx, ny = int(W / cell), int(Dp / cell)
    seen = np.zeros((ny, nx), bool)
    xs = (np.arange(nx) + 0.5) * cell
    ys = (np.arange(ny) + 0.5) * cell
    X, Y = np.meshgrid(xs, ys)
    pts = []
    for p in traces:
        try:
            with open(p) as f:
                for i, line in enumerate(f):
                    if i % 10:
                        continue
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if "true_x" in r:
                        pts.append((r["true_x"], r["true_y"]))
        except OSError:
            pass
    if not pts:
        return None
    for px, py in pts:
        seen |= (X - px) ** 2 + (Y - py) ** 2 <= radius ** 2
    return round(float(seen.mean()), 4)


def run(dogs, port, duration, layout_path, pose_heading="ring", brain="connectome", seed=0,
        trace_dir="results/hive/twodog/traces", poll_s=1.0) -> dict:
    import uvicorn

    from vdog.hive import node
    from vdog.hive.layout import load_layout
    from vdog.hive.server import create_app

    layout = load_layout(layout_path)
    truth = layout.get("landmarks") or []
    app = create_app(layout_path, None)
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if requests.get(url + "/state", timeout=0.5).ok:
                break
        except Exception:  # noqa: BLE001
            time.sleep(0.1)
    else:
        raise RuntimeError(f"hive did not start on {port}")

    results: dict[str, dict] = {d: {} for d in dogs}
    threads = []
    for i, d in enumerate(dogs):
        argv = ["--dog", d, "--mock", "--camera", "mock", "--hive", url, "--duration", str(duration),
                "--layout", layout_path, "--pose-heading", pose_heading, "--brain", brain,
                "--seed", str(seed + 1000 * i), "--trace-dir", trace_dir, "--quiet"]
        t = threading.Thread(target=node.main, kwargs={"argv": argv, "result": results[d]}, daemon=True)
        threads.append(t)
    t0 = time.monotonic()
    for t in threads:
        t.start()
    first_t: dict[int, float] = {}
    timeline = []
    while any(t.is_alive() for t in threads):
        time.sleep(poll_s)
        try:
            st = requests.get(url + "/state", timeout=2).json()
        except Exception:  # noqa: BLE001
            continue
        el = time.monotonic() - t0
        sc = score(st, truth)
        for i in sc["found_idx"]:
            first_t.setdefault(i, round(el, 1))
        timeline.append({"t": round(el, 1), "found": sc["found"], "false": sc["false"]})
        if el > duration + 30:
            break
    for t in threads:
        t.join(5)
    time.sleep(0.5)  # let the posters drain
    st = requests.get(url + "/state", timeout=3).json()
    srv.should_exit = True
    th.join(5)
    sc = score(st, truth)
    t_all = max(first_t.values()) if len(first_t) == len(truth) and truth else None
    traces = [r.get("trace") for r in results.values() if r.get("trace")]
    return {"dogs": list(dogs), "n_dogs": len(dogs), "pose_heading": pose_heading, "brain": brain,
            "seed": seed, "duration_s": duration, **sc, "n_truth": len(truth),
            "time_to_all_s": t_all, "first_found_s": {str(k): v for k, v in sorted(first_t.items())},
            "true_explored_frac": _true_explored(traces, layout),
            "landmarks": st.get("landmarks"), "node_stats": {d: r.get("stats") for d, r in results.items()},
            "timeline": timeline, "traces": traces}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dogs", nargs="+", default=["A"])
    p.add_argument("--port", type=int, default=8821)
    p.add_argument("--duration", type=float, default=90)
    p.add_argument("--layout", default="results/hive/twodog/layout.json")
    p.add_argument("--pose-heading", choices=("ring", "gyro"), default="ring")
    p.add_argument("--brain", choices=("connectome", "rewired", "baseline"), default="connectome")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--trace-dir", default="results/hive/twodog/traces")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    if a.port == 8800:
        raise SystemExit("port 8800 is the live demo Hive: use 8820+")
    r = run(a.dogs, a.port, a.duration, a.layout, a.pose_heading, a.brain, a.seed, a.trace_dir)
    s = json.dumps(r)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            f.write(s)
    print(json.dumps({k: r[k] for k in ("dogs", "pose_heading", "brain", "seed", "found", "mean_err_m",
                                        "false", "time_to_all_s", "explored_frac", "true_explored_frac")}))


if __name__ == "__main__":
    main()
