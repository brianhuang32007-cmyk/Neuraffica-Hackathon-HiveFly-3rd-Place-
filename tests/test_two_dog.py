"""Smoke tests for the two-dog simulation harness (vdog/hive/sim.py). Mock robot only."""
import os

from vdog.hive.sim import run, score

LAYOUT = "results/hive/twodog/layout.json"
TRUTH = [{"kind": "exit", "x": 0.6, "y": 5.95}, {"kind": "extinguisher", "x": 4.0, "y": 0.05}]


def test_score_matches_kind_and_radius():
    st = {"landmarks": [
        {"id": "L1", "kind": "exit", "x": 0.9, "y": 5.55},          # 0.5 m off: found
        {"id": "L2", "kind": "exit", "x": 4.0, "y": 0.1},           # wrong kind there: false
        {"id": "L3", "kind": "extinguisher", "x": 7.0, "y": 3.0}],  # nowhere near: false
        "stats": {"explored_frac": 0.2}}
    s = score(st, TRUTH)
    assert s["found"] == 1 and s["false"] == 2
    assert abs(s["mean_err_m"] - 0.5) < 1e-6
    assert score({"landmarks": []}, TRUTH)["mean_err_m"] is None


def test_two_dog_sim_smoke(tmp_path):
    assert os.path.exists(LAYOUT)
    r = run(["A", "B"], 8839, 6, LAYOUT, "gyro", "baseline", seed=0, trace_dir=str(tmp_path), poll_s=0.5)
    assert r["n_dogs"] == 2 and r["n_truth"] == 4
    for d in ("A", "B"):
        assert r["node_stats"][d]["ticks"] > 30
        assert r["node_stats"][d]["poses"] > 10
    assert 0 <= r["found"] <= 4 and r["false"] >= 0
    assert r["explored_frac"] is not None and r["explored_frac"] > 0
