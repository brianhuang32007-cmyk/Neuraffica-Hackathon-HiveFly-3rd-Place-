"""Two-dog experiment in simulation: one dog vs two dogs, through the real node code and a real
Hive (one Hive per run, own port 8821+), scored against the true landmark positions.

    PYTHONPATH=. .venv/bin/python scripts/two_dog_experiment.py [--duration 90] [--seeds 0 1 2]
        [--workers 2] [--no-brains] [--aggregate-only]

Runs are split over --workers processes (<= 3); inside a worker each run is a thread pair
(Hive + nodes) on its own port. Writes results/hive/twodog/{runs/*.json, results.json, table.md,
one_vs_two.png}.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as S
import subprocess
import sys
import threading

OUT = "results/hive/twodog"
LAYOUT = f"{OUT}/layout.json"


def configs(seeds, brains=True):
    cs = []
    for ph in ("ring", "gyro"):
        for dogs in (["A"], ["A", "B"]):
            for s in seeds:
                cs.append({"dogs": dogs, "pose_heading": ph, "brain": "connectome", "seed": s})
    if brains:
        for br in ("rewired", "baseline"):
            for dogs in (["A"], ["A", "B"]):
                for s in seeds:
                    cs.append({"dogs": dogs, "pose_heading": "ring", "brain": br, "seed": s})
    for i, c in enumerate(cs):
        c["port"] = 8821 + i
        c["name"] = f"{''.join(c['dogs'])}_{c['brain']}_{c['pose_heading']}_s{c['seed']}"
    return cs


def worker(cs, duration, batch=6):
    from vdog.hive.sim import run

    def one(c):
        try:
            r = run(c["dogs"], c["port"], duration, LAYOUT, c["pose_heading"], c["brain"], c["seed"],
                    trace_dir=f"{OUT}/traces/{c['name']}")  # node trace names are per second: one dir per run
            r["name"] = c["name"]
        except Exception as e:  # noqa: BLE001
            r = {**c, "error": repr(e)}
        with open(f"{OUT}/runs/{c['name']}.json", "w") as f:
            json.dump(r, f)
        print(f"done {c['name']}: found {r.get('found')} err {r.get('mean_err_m')} "
              f"t_all {r.get('time_to_all_s')} false {r.get('false')}", flush=True)

    for b in range(0, len(cs), batch):  # keep the GIL/CPU load modest
        ths = [threading.Thread(target=one, args=(c,)) for c in cs[b:b + batch]]
        for t in ths:
            t.start()
        for t in ths:
            t.join()


def _m(v):
    v = [x for x in v if x is not None]
    return (round(S.mean(v), 3), round(S.pstdev(v), 3) if len(v) > 1 else 0.0) if v else (None, None)


def aggregate(cs):
    runs = []
    for c in cs:
        p = f"{OUT}/runs/{c['name']}.json"
        if os.path.exists(p):
            with open(p) as f:
                r = json.load(f)
            r.pop("timeline", None)
            runs.append(r)
    groups = {}
    for r in runs:
        if "error" in r:
            continue
        k = (r["brain"], r["pose_heading"], r["n_dogs"])
        groups.setdefault(k, []).append(r)
    rows = []
    for (br, ph, nd), rs in sorted(groups.items(), key=lambda kv: (kv[0][0] != "connectome", kv[0])):
        n_all = sum(1 for r in rs if r["time_to_all_s"] is not None)
        rows.append({"brain": br, "pose_heading": ph, "n_dogs": nd, "n_seeds": len(rs),
                     "found": _m([r["found"] for r in rs]), "found_per_seed": [r["found"] for r in rs],
                     "mean_err_m": _m([r["mean_err_m"] for r in rs]),
                     "err_per_seed": [r["mean_err_m"] for r in rs],
                     "time_to_all_s": _m([r["time_to_all_s"] for r in rs]), "all_found_runs": n_all,
                     "explored_frac": _m([r["explored_frac"] for r in rs]),
                     "true_explored_frac": _m([r["true_explored_frac"] for r in rs]),
                     "false": _m([r["false"] for r in rs])})
    with open(f"{OUT}/results.json", "w") as f:
        json.dump({"rows": rows, "runs": runs, "match_radius_m": 1.0,
                   "notes": "mean +- pstdev over seeds; time_to_all over runs that found all 4"}, f, indent=1)
    lines = ["| brain | pose heading | dogs | seeds | landmarks found (of 4) | mean map error (m) | "
             "time to find all (s) [runs] | explored (Hive map) | explored (true path) | false landmarks |",
             "|---|---|---|---|---|---|---|---|---|---|"]

    def f(t, d=2):
        return "n/a" if t[0] is None else f"{t[0]:.{d}f} +- {t[1]:.{d}f}"

    for r in rows:
        lines.append(f"| {r['brain']} | {r['pose_heading']} | {r['n_dogs']} | {r['n_seeds']} | {f(r['found'])} "
                     f"{r['found_per_seed']} | {f(r['mean_err_m'])} | {f(r['time_to_all_s'], 0)} "
                     f"[{r['all_found_runs']}/{r['n_seeds']}] | {f(r['explored_frac'])} | "
                     f"{f(r['true_explored_frac'])} | {f(r['false'])} |")
    with open(f"{OUT}/table.md", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    plot(rows)
    return rows


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    main = [r for r in rows if r["brain"] == "connectome"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    cols = {1: "#8a8f98", 2: "#2a6fdb"}
    for ax, key, per, title in ((axs[0], "found", "found_per_seed", "Landmarks found (of 4)"),
                                (axs[1], "mean_err_m", "err_per_seed", "Mean map error of found landmarks (m)")):
        xt, xl = [], []
        for gi, ph in enumerate(("ring", "gyro")):
            for nd in (1, 2):
                r = next((r for r in main if r["pose_heading"] == ph and r["n_dogs"] == nd), None)
                if r is None or r[key][0] is None:
                    continue
                x = gi * 3 + (nd - 1)
                ax.bar(x, r[key][0], color=cols[nd], width=0.8, alpha=0.85,
                       label=("one dog" if nd == 1 else "two dogs") if gi == 0 else None)
                vals = [v for v in r[per] if v is not None]
                ax.scatter([x + (i - (len(vals) - 1) / 2) * 0.12 for i in range(len(vals))], vals,
                           color="black", s=18, zorder=3)
                xt.append(x)
                xl.append(f"{'1 dog' if nd == 1 else '2 dogs'}\n{ph} heading")
        ax.set_xticks(xt, xl, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylim(0, 4.3)
    axs[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("HiveFly simulation: one dog vs two dogs (connectome brain, dots = seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/one_vs_two.png", dpi=150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--duration", type=float, default=90)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--workers", type=int, default=2, help="worker processes (+1 parent: keep total <= 3)")
    p.add_argument("--no-brains", action="store_true")
    p.add_argument("--aggregate-only", action="store_true")
    p.add_argument("--worker-index", type=int, default=None)
    a = p.parse_args()
    cs = configs(a.seeds, not a.no_brains)
    os.makedirs(f"{OUT}/runs", exist_ok=True)
    if a.worker_index is not None:
        worker(cs[a.worker_index::a.workers], a.duration)
        return
    if not a.aggregate_only:
        nw = max(1, min(2, a.workers))
        base = [sys.executable, __file__, "--duration", str(a.duration), "--workers", str(nw),
                "--seeds", *map(str, a.seeds)] + (["--no-brains"] if a.no_brains else [])
        ps = [subprocess.Popen(base + ["--worker-index", str(i)]) for i in range(nw)]
        for pr in ps:
            pr.wait()
    aggregate(cs)


if __name__ == "__main__":
    main()
