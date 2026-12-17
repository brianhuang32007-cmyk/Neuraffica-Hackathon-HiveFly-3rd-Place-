#!/usr/bin/env python3
"""Replay synthetic depth sequences through the obstacle avoiders -> results/hive/obstacle/table.md.

Readings arrive at 4 Hz (the measured /obstacle rate with the real camera). Noise is modelled on the
saved real samples (results/hive/cloud/samples): ~10 % multiplicative frame-to-frame jitter on each
third and ~10 % dropouts (null). Threats: an obstacle approaching from 2.0 m to 0.2 m at 0.1-0.4 m/s
in the left / centre / right third (the other thirds see a far wall ~2.5 m or nothing). Non-threats:
an object passing by the side at 0.8 m, and static clutter at 1.0 m. A run "stops in time" if the
avoider fires while the true distance is still >= 0.3 m."""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vdog.hive.obstacle import FlyAvoider, ThresholdAvoider  # noqa: E402

HZ, NOISE, DROP = 4.0, 0.10, 0.10
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "hive", "obstacle")


def noisy(d, rng):
    if d is None or d > 3.0 or rng.random() < DROP:
        return None
    return round(float(d * (1 + NOISE * rng.standard_normal())), 3)


def approach(side, speed, rng):
    d, seq = 2.0, []
    while d > 0.2:
        true = {"left": 2.6, "centre": 2.6, "right": 2.6}
        true[side] = d
        if side == "centre":  # a centred object also fills the inner part of the neighbouring thirds
            true["left"] = true["right"] = d * 1.25
        seq.append((d, true))
        d -= speed / HZ
    return seq


def pass_by(rng, side="left"):  # object at 0.8 m lateral distance enters/exits the side third
    seq = []
    for i in range(int(6 * HZ)):
        true = {"left": 2.6, "centre": 2.6, "right": 2.6}
        if 1.5 * HZ < i < 4.5 * HZ:
            true[side] = 0.8
        seq.append((0.8, true))
    return seq


def clutter(rng):
    return [(1.0, {"left": 1.0, "centre": 1.1, "right": 1.0}) for _ in range(int(8 * HZ))]


def run(av, seq, rng):
    for d, true in seq:
        r = {k + "_m": noisy(v, rng) for k, v in true.items()}
        if all(v is None for v in r.values()):
            r = None
        else:
            r["ok"] = True
        act = av.step(r, 1.0 / HZ)
        if act:
            return d, act
    return None, None


def make(kind):
    return {"fly": lambda: FlyAvoider("connectome"), "fly (no mirror)": lambda: FlyAvoider("connectome", mirror=False),
            "rewired": lambda: FlyAvoider("rewired", seed=1), "threshold": ThresholdAvoider}[kind]()


def main(reps=6):
    kinds = ["fly", "fly (no mirror)", "rewired", "threshold"]
    rows = []
    for k in kinds:
        rng = np.random.default_rng(0)
        n = stop = side_ok = side_n = 0
        dists, per_side = [], {"left": [0, 0], "centre": [0, 0], "right": [0, 0]}
        for side in ("left", "centre", "right"):
            for speed in (0.1, 0.2, 0.3, 0.4):
                for _ in range(reps):
                    d, act = run(make(k), approach(side, speed, rng), rng)
                    n += 1
                    per_side[side][1] += 1
                    if d is not None and d >= 0.3:
                        stop += 1
                        per_side[side][0] += 1
                        dists.append(d)
                    if act and side != "centre":
                        side_n += 1
                        side_ok += act["turn"] == ("right" if side == "left" else "left")
        fa = fn = 0
        for _ in range(reps * 2):
            for seq in (pass_by(rng, "left"), pass_by(rng, "right"), clutter(rng)):
                d, act = run(make(k), seq, rng)
                fn += 1
                fa += act is not None
        rows.append((k, stop / n, np.mean(dists) if dists else float("nan"), fa / fn,
                     side_ok / side_n if side_n else float("nan"), per_side))
        print(rows[-1], flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "table.md"), "w") as f:
        f.write("# Obstacle avoidance: synthetic replay (scripts/obstacle_eval.py)\n\n")
        f.write(f"{reps * 12} approaches per avoider (left/centre/right x 0.1/0.2/0.3/0.4 m/s x {reps}), "
                f"{reps * 6} non-threat runs (pass-by at 0.8 m left/right, static clutter at 1.0 m); "
                f"readings at {HZ:.0f} Hz, {NOISE:.0%} multiplicative noise, {DROP:.0%} dropouts.\n\n")
        f.write("| avoider | stop before 0.3 m | mean stop dist (m) | false stops (non-threat) | correct turn side | stop L / C / R |\n")
        f.write("|---|---|---|---|---|---|\n")
        for k, s, md, fa, so, ps in rows:
            f.write(f"| {k} | {s:.0%} | {md:.2f} | {fa:.0%} | {so:.0%} | "
                    + " / ".join(f"{ps[x][0]}/{ps[x][1]}" for x in ("left", "centre", "right")) + " |\n")
    print(open(os.path.join(OUT, "table.md")).read())


if __name__ == "__main__":
    main()
