"""Hive memory sharing experiment: does dog B respond as if it learned what dog A learned?

Per (wiring, seed s), three brains with the same wiring, graph_seed = s and
pattern_seed = s (so "exit" is the same electrodes on all three) but different
noise seeds:
  A (noise 1000+s): 20 x ["exit" + dopamine (safe channel DANs), "extinguisher" no dopamine]
  C (noise 3000+s): the mirror: 20 x ["extinguisher" + dopamine, "exit" no dopamine]
  B (noise 2000+s): never trained.
B is measured (threat_value, static estimate and 3 live test trials on B's own
spiking) for exit / extinguisher / hazard under:
  none      - nothing imported (no-transfer control)
  from_A    - A's delta imported (mode="replace")
  from_C    - C's delta imported (other-landmark control; should not lower exit)
Two-way: A imports C's delta and C imports A's delta with mode="merge"; each should
then show both memories. Merge idempotence is checked on the weights.

Usage: PYTHONPATH=. .venv/bin/python scripts/share_demo.py [--seeds 10 11 12 13 14]
       [--workers 3] [--report-only]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

OUT = "results/hive/share"
EXIT, EXT, HAZ = 0, 1, 2
N_TRAIN, N_LIVE = 20, 3


def measure(m, live=True):
    r = {}
    for name, p in (("exit", EXIT), ("extinguisher", EXT), ("hazard", HAZ)):
        r[f"{name}_static"] = m.threat_value(p)
        if live:
            r[f"{name}_live"] = m.threat_value(p, n_trials=N_LIVE)
    r["gap_static"] = r["extinguisher_static"] - r["exit_static"]
    if live:
        r["gap_live"] = r["extinguisher_live"] - r["exit_live"]
    return r


def run_job(args):
    wiring, s = args
    from vdog.hive.synapse_share import (delta_size, export_delta, import_delta,
                                         make_brain, reset_weights)
    t0 = time.time()
    kw = dict(wiring=wiring, graph_seed=s, pattern_seed=s)
    A = make_brain(noise_seed=1000 + s, **kw)
    C = make_brain(noise_seed=3000 + s, **kw)
    B = make_brain(noise_seed=2000 + s, **kw)
    for _ in range(N_TRAIN):
        A.present(EXIT, "safe"); A.present(EXT, "threat")
        C.present(EXT, "safe"); C.present(EXIT, "threat")
    dA, dC = export_delta(A, label="exit"), export_delta(C, label="extinguisher")
    os.makedirs(f"{OUT}/deltas", exist_ok=True)
    for tag, d in (("A_exit", dA), ("C_extinguisher", dC)):
        with open(f"{OUT}/deltas/{wiring}_s{s}_{tag}.json", "w") as f:
            json.dump(d, f, separators=(",", ":"))
    res = {"wiring": wiring, "seed": s, "donor_A": measure(A, live=False),
           "donor_C": measure(C, live=False),
           "size_A": delta_size(dA), "size_C": delta_size(dC)}
    res["B_none"] = measure(B)
    import_delta(B, dA, "replace"); res["B_from_A"] = measure(B)
    reset_weights(B)
    import_delta(B, dC, "replace"); res["B_from_C"] = measure(B)
    reset_weights(B)
    res["B_none_end"] = measure(B, live=False)
    # two-way merge
    import_delta(A, dC, "merge"); res["A_merged"] = measure(A)
    import_delta(C, dA, "merge"); res["C_merged"] = measure(C)
    wA = A.dish.weights("da").copy()
    import_delta(A, dC, "merge")
    res["merge_idempotent_maxdiff"] = float(np.abs(A.dish.weights("da") - wA).max())
    res["wall_s"] = time.time() - t0
    print(f"done {wiring} s{s} in {res['wall_s']:.0f}s", flush=True)
    return res


def make_profiles(seeds, wirings):
    """Frozen-backend data: for dog B (noise 2000+s) the calibrated KC profile as
    (readout synapse index, profile x initial weight) per landmark, so the frozen
    hook computes B's static threat_value from a delta without Brian2."""
    from vdog.hive.synapse_share import LANDMARKS, make_brain
    path = f"{OUT}/frozen_profiles.json"
    P = json.load(open(path)) if os.path.exists(path) else {}
    for w in wirings:
        for s in seeds:
            B = make_brain(w, noise_seed=2000 + s, graph_seed=s, pattern_seed=s)
            B.calibrate()
            L = {}
            for k, p in LANDMARKS.items():
                c = B.profile[p][B.pre] * B.w_init
                syn = np.flatnonzero(B.readout_syn & (c > 0))
                L[k] = {"syn": syn.tolist(), "w": [float(x) for x in c[syn]]}
            P[f"{w}_s{s}"] = {"n_syn": int(len(B.w_init)), "noise_seed": 2000 + s,
                              "landmarks": L}
            print("profile", w, s, {k: len(v["syn"]) for k, v in L.items()}, flush=True)
    with open(path, "w") as f:
        json.dump(P, f)


def compression_table(wirings=("flywire", "shuffled")):
    """Delta size vs fidelity: drop |dw| < thr, compare dog B's static exit/extinguisher
    threat_value (frozen profiles) with the full delta. No simulation."""
    from vdog.hive.synapse_share import delta_rel
    path = f"{OUT}/frozen_profiles.json"
    if not os.path.exists(path):
        return []
    P = json.load(open(path))
    out = ["## Delta compression (dog B static threat_value, exit / extinguisher)", "",
           "| wiring | seed | min_abs | synapses sent | JSON KiB | exit | extinguisher |",
           "|---|---|---|---|---|---|---|"]
    for key, prof in sorted(P.items()):
        w, s = key.split("_s")
        f = f"{OUT}/deltas/{w}_s{s}_A_exit.json"
        if w not in wirings or not os.path.exists(f):
            continue
        d = json.load(open(f))
        for thr in (1e-6, 1e-3, 1e-2, 3e-2):
            keep = [i for i, x in enumerate(d["dw"]) if abs(x) > thr]
            dd = {**d, "idx": [d["idx"][i] for i in keep],
                  "dw": [round(d["dw"][i], 4 if thr >= 1e-3 else 7) for i in keep]}
            r = delta_rel(dd)
            v = {k: (np.asarray(L["w"]) * r[np.asarray(L["syn"], int)]).sum() / sum(L["w"])
                 for k, L in prof["landmarks"].items()}
            kib = len(json.dumps(dd, separators=(",", ":"))) / 1024
            out.append(f"| {w} | {s} | {thr:g} | {len(keep)} | {kib:.1f} | {v['exit']:.3f} | "
                       f"{v['extinguisher']:.3f} |")
    return out + [""]


def fmt(x):
    return f"{x:.3f}"


def report(rows):
    lines = ["# Hive synapse sharing: dog B imports dog A's learned mushroom-body change",
             "",
             "threat_value: ~1.0 untrained, lower = learned safe. gap = extinguisher - exit",
             "(positive = exit specifically learned). static = no-simulation estimate from B's",
             f"calibrated KC profile; live = mean of {N_LIVE} fresh test trials on B's own spiking.",
             "B is never trained. A: exit + safe-channel DAN dopamine, extinguisher unpaired (x20).",
             "C: mirror (extinguisher paired, exit unpaired). Same wiring/graph/pattern map,",
             "different noise seeds.", ""]
    summ = {}
    for wiring in ("flywire", "shuffled"):
        R = [r for r in rows if r["wiring"] == wiring]
        if not R:
            continue
        lines += [f"## {wiring}", "",
                  "| seed | cond | exit static | ext static | gap static | exit live | ext live | gap live | hazard live |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(R, key=lambda r: r["seed"]):
            dA = r["donor_A"]
            lines.append(f"| {r['seed']} | donor A (trained) | {fmt(dA['exit_static'])} | "
                         f"{fmt(dA['extinguisher_static'])} | {fmt(dA['gap_static'])} | | | | |")
            for c in ("B_none", "B_from_A", "B_from_C"):
                m = r[c]
                lines.append(f"| {r['seed']} | {c} | {fmt(m['exit_static'])} | {fmt(m['extinguisher_static'])} | "
                             f"{fmt(m['gap_static'])} | {fmt(m['exit_live'])} | {fmt(m['extinguisher_live'])} | "
                             f"{fmt(m['gap_live'])} | {fmt(m['hazard_live'])} |")
        lines += ["", f"Means over {len(R)} seeds (± SD):", "",
                  "| cond | exit static | ext static | gap static | exit live | ext live | gap live | n seeds gap_live>0 |",
                  "|---|---|---|---|---|---|---|---|"]
        summ[wiring] = {}
        for c in ("B_none", "B_from_A", "B_from_C", "A_merged", "C_merged"):
            keys = ["exit_static", "extinguisher_static", "gap_static", "exit_live",
                    "extinguisher_live", "gap_live"]
            M = {k: np.array([r[c][k] for r in R]) for k in keys}
            summ[wiring][c] = {k: [float(M[k].mean()), float(M[k].std(ddof=1)) if len(R) > 1 else 0.0]
                               for k in keys}
            npos = int((M["gap_live"] > 0).sum())
            lines.append(f"| {c} | " + " | ".join(f"{M[k].mean():.3f} ± {M[k].std(ddof=1) if len(R) > 1 else 0:.3f}"
                                                   for k in keys) + f" | {npos}/{len(R)} |")
        dg = np.array([r["donor_A"]["gap_static"] for r in R])
        lines += ["", f"Donor A gap_static mean {dg.mean():.3f}; donor C gap_static mean "
                  f"{np.mean([r['donor_C']['gap_static'] for r in R]):.3f} (negative = extinguisher learned).",
                  f"Two-way merge: A_merged / C_merged rows above (both exit and extinguisher should be low). "
                  f"Merge idempotence max |dw| over seeds: "
                  f"{max(r['merge_idempotent_maxdiff'] for r in R):.2e}.", ""]
        sz = [r["size_A"] for r in R]
        lines += [f"Delta size (A): {np.mean([z['n_changed'] for z in sz]):.0f} of {sz[0]['n_syn']} KC->MBON "
                  f"synapses changed on average (min {min(z['n_changed'] for z in sz)}, max "
                  f"{max(z['n_changed'] for z in sz)}), JSON {np.mean([z['json_bytes'] for z in sz]) / 1024:.1f} KiB "
                  f"mean (max {max(z['json_bytes'] for z in sz) / 1024:.1f} KiB).", ""]
    lines += compression_table()
    with open(f"{OUT}/table.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(f"{OUT}/table.json", "w") as f:
        json.dump({"rows": rows, "summary": summ, "n_train": N_TRAIN, "n_live": N_LIVE}, f, indent=1)
    chart(summ)
    print("\n".join(lines))


def chart(summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = [("B_none", "B: no transfer"), ("B_from_A", "B: imports A\n(A learned exit)"),
             ("B_from_C", "B: imports C\n(C learned extinguisher)")]
    fig, axes = plt.subplots(1, len(summ), figsize=(5.2 * len(summ), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (wiring, S) in zip(axes, summ.items()):
        x = np.arange(len(conds))
        for j, (k, lab, col) in enumerate((("exit_live", "exit", "#2a6fdb"),
                                            ("extinguisher_live", "extinguisher", "#e07b39"))):
            mu = [S[c][k][0] for c, _ in conds]
            sd = [S[c][k][1] for c, _ in conds]
            ax.bar(x + (j - 0.5) * 0.36, mu, 0.36, yerr=sd, capsize=3, label=lab, color=col)
        ax.axhline(1.0, color="0.5", lw=0.8, ls="--")
        ax.set_xticks(x, [l for _, l in conds], fontsize=8)
        ax.set_title(f"{wiring} wiring (dog B, live test trials)")
        ax.set_ylim(0.5, 1.1)
    axes[0].set_ylabel("threat_value (lower = learned safe)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/share_bars.png", dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[10, 11, 12, 13, 14])
    ap.add_argument("--wirings", nargs="+", default=["flywire", "shuffled"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--profiles", action="store_true", help="only write frozen_profiles.json")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    raw = f"{OUT}/runs.jsonl"
    if a.profiles:
        make_profiles(a.seeds, a.wirings)
        return
    if not a.report_only:
        jobs = [(w, s) for s in a.seeds for w in a.wirings]
        with Pool(min(a.workers, 3)) as pool, open(raw, "a") as f:
            for r in pool.imap_unordered(run_job, jobs):
                f.write(json.dumps(r) + "\n"); f.flush()
    rows = {}
    for line in open(raw):
        r = json.loads(line)
        rows[(r["wiring"], r["seed"])] = r          # last run per (wiring, seed) wins
    report(list(rows.values()))


if __name__ == "__main__":
    main()
