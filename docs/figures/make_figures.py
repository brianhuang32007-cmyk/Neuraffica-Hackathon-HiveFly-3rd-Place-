"""Build the README charts from recorded results and from the project's own code.

    PYTHONPATH=. .venv/bin/python docs/figures/make_figures.py [name ...]

Nothing here is simulated to look nice: charts read results/*, and the circuit figures run the
same classes the robots run. Needs the Neuraffica kit (see README, "Run it"), not VirtualDish.
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import collections
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = "docs/images"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FLY, SHUF, RAND, BASE = "#257de0", "#f47230", "#00b894", "#8a8a8a"  # wiring identity, everywhere
EXIT, EXT = "#008a17", "#ec4647"
WIRE = {"flywire": ("FlyWire wiring", FLY), "shuffled": ("Shuffled wiring", SHUF), "random": ("Random wiring", RAND)}

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 12, "text.color": INK,
    "axes.labelcolor": INK2, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 13,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "figure.facecolor": "white", "savefig.facecolor": "white", "lines.solid_capstyle": "round"})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=170, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", name)


def head(fig, title, sub, y=1.0):
    fig.text(0.0, y + 0.055, title, fontsize=17, fontweight="bold", ha="left", va="bottom")
    fig.text(0.0, y + 0.045, sub, fontsize=12, color=INK2, ha="left", va="top")


def rows(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def ci(x, n=4000, seed=0):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return x.mean(), *np.percentile(b, [2.5, 97.5])


def group(rs):
    g = collections.defaultdict(list)
    for r in rs:
        c = r["cfg"]
        g[(c["reflex"], c["memory"], c["wiring"], c["condition"])].append(r)
    return g


# ------------------------------------------------------------------ training
def patterns():
    from vdog.episodes import PATTERNS, THREAT_PATTERNS, make_pattern_episode, onset_index, proximity

    names = ["Head-on, fast", "From the left", "From the right, slow", "Cart stops short on the left",
             "Door swings near on the right", "Person stops in front"]
    fig, axs = plt.subplots(2, 3, figsize=(12.5, 5.6), sharex=True, sharey=True)
    for p, ax in enumerate(axs.flat):
        rep = make_pattern_episode(p, np.random.default_rng(5 + p))
        pl, pr = proximity(rep.ep)
        i0 = onset_index(rep.ep)
        t = rep.ep.t - rep.ep.t[i0]
        ax.axvspan(0, 0.15, color="#fff0c2", lw=0)
        ax.plot(t, pl, color=FLY, lw=2)
        ax.plot(t, pr, color=SHUF, lw=2)
        ax.set_xlim(-0.4, 1.6)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"{names[p]}: {'a real threat' if p in THREAT_PATTERNS else 'harmless'}", fontsize=12)
    for ax in axs[1]:
        ax.set_xlabel("seconds after the sensor first responds")
    for ax in axs[:, 0]:
        ax.set_ylabel("proximity (0 to 1)")
    fig.legend(handles=[Line2D([], [], color=FLY, lw=2, label="left sensor"), Line2D([], [], color=SHUF, lw=2, label="right sensor"),
                        Patch(color="#fff0c2", label="first 150 ms: the memory must name the pattern here")],
               loc="lower left", ncol=3, bbox_to_anchor=(0.0, -0.06))
    fig.tight_layout()
    head(fig, "The six approach patterns the memory is trained on",
         "One simulated example of each, as seen by the robot's two infrared sensors at 28 readings a second.")
    save(fig, "training-patterns")


def curves():
    g = group(rows("results/sweep_dan.jsonl"))
    fig, ax = plt.subplots(figsize=(10.5, 5.2))

    def line(key, label, color, ls="-", z=3, dy=0.0):
        rs = g[key]
        x = [c["n_train"] for c in rs[0]["curve"]]
        M = np.array([[c["false_alarms_per_min"] for c in r["curve"]] for r in rs])
        st = np.array([ci(M[:, i]) for i in range(M.shape[1])])
        ax.fill_between(x, st[:, 1], st[:, 2], color=color, alpha=0.10, lw=0)
        ax.plot(x, st[:, 0], color=color, lw=2.2, ls=ls, marker="o", ms=7, mec="white", mew=1.6, zorder=z)
        ax.text(x[-1] + 1.2, st[-1, 0] + dy, f"{label}  {st[-1, 0]:.2f}", va="center", fontsize=11.5)

    line(("fly", "virtualdish_dan", "flywire", "plasticity_off"), "FlyWire, learning off", "#9dc8f7", z=2)
    line(("fly", "virtualdish_dan", "random", "plastic"), "Random wiring", RAND)
    line(("fly", "virtualdish_dan", "shuffled", "plastic"), "Shuffled wiring", SHUF, dy=0.1)
    line(("fly", "virtualdish_dan", "flywire", "plastic"), "FlyWire wiring", FLY, z=5, dy=0.16)
    line(("fly", "table", "na", "na"), "Lookup table (baseline)", BASE, z=4, dy=-0.22)
    ax.set_xlim(-1, 60.5)
    ax.set_ylim(-0.25, 6.6)
    ax.set_xlabel("training episodes")
    ax.set_ylabel("false alarms per minute")
    ax.grid(axis="x", visible=False)
    head(fig, "Training cuts false alarms, and the fly's real wiring does it best of the three wirings",
         "Mean over 10 held-out seeds, 200 unseen test episodes each. Bands are 95% bootstrap intervals.", 0.9)
    save(fig, "training-curves")


def controls():
    ga, gb = group(rows("results/sweep.jsonl")), group(rows("results/sweep_dan.jsonl"))
    conds = [("plastic", "Dopamine paired\nwith the pattern"), ("unpaired", "Same dopamine,\nwrong time"), ("plasticity_off", "Learning\nswitched off")]
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.9), sharey=True)
    for ax, g, mem, ttl in ((axs[0], ga, "virtualdish", "Version 1: dopamine applied to every output neuron"),
                            (axs[1], gb, "virtualdish_dan", "Version 2: dopamine through the fly's own neurons")):
        start = np.mean([r["before_false_alarms_per_min"] for r in g[("fly", "none", "na", "na")]])
        ax.axhline(start, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=2)
        left = mem == "virtualdish"
        ax.text(-0.46 if left else 2.46, start + 0.1, f"before training {start:.2f}", ha="left" if left else "right", va="bottom", fontsize=10.5, color=INK2)
        for i, (c, _) in enumerate(conds):
            for j, w in enumerate(("flywire", "shuffled", "random")):
                rs = g.get(("fly", mem, w, c))
                x = i + (j - 1) * 0.25
                if not rs:
                    ax.text(x, 0.1, "not\nrun", ha="center", va="bottom", fontsize=9.5, color=INK2)
                    continue
                m, lo, hi = ci([r["after_false_alarms_per_min"] for r in rs])
                ax.bar(x, m, 0.22, color=WIRE[w][1], zorder=3)
                ax.plot([x, x], [lo, hi], color=INK, lw=1.2, zorder=4)
                ax.text(x, hi + 0.09, f"{m:.2f}", ha="center", va="bottom", fontsize=10,
                        bbox=dict(fc="white", ec="none", pad=0.6), zorder=5)
        ax.set_xticks(range(3), [t for _, t in conds])
        ax.set_title(ttl)
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(0, 6.9)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
    axs[0].set_ylabel("false alarms per minute after training")
    fig.legend(handles=[Patch(color=c, label=l) for l, c in WIRE.values()], loc="lower left", ncol=3, bbox_to_anchor=(0.0, -0.07))
    fig.tight_layout()
    head(fig, "What we changed when the first version failed its own control",
         "In version 1 random wiring learned better than the real brain. Sending dopamine through the connectome reversed that.\n"
         "10 seeds per bar; lines are 95% bootstrap intervals.", 1.04)
    save(fig, "training-controls")


def threat_values():
    from vdog.room import Room

    g = group(rows("results/sweep_dan.jsonl"))
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 4.5), sharey=True)
    rng = np.random.default_rng(0)
    for ax, w in zip(axs, WIRE):
        pts = {0: [], 1: []}
        for r in g[("fly", "virtualdish_dan", w, "plastic")]:
            room = Room(int(r["cfg"]["room_seed"]))
            for p in room.patterns:
                pts[0 if p in room.harmless else 1].append(r["threat_value"][str(p)])
        for k, v in pts.items():
            ax.scatter(k + rng.uniform(-0.17, 0.17, len(v)), v, s=52, color=WIRE[w][1], ec="white", lw=1.2, zorder=3)
            ax.plot([k - 0.27, k + 0.27], [np.mean(v)] * 2, color=INK, lw=2, zorder=4)
            ax.text(k + 0.31, np.mean(v), f"{np.mean(v):.2f}", va="center", fontsize=11)
        ax.axhline(1, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=2)
        ax.set_xticks([0, 1], ["harmless\n(got dopamine)", "real threats\n(no dopamine)"])
        ax.set_xlim(-0.5, 1.6)
        ax.set_title(WIRE[w][0])
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("learned threat value\n(1 = untrained, lower = learned safe)")
    fig.tight_layout()
    head(fig, "What the synapses learned, pattern by pattern",
         "Each dot is one pattern in one room after 60 training episodes (10 rooms). Black bars are means.")
    save(fig, "learned-values")


def synapses():
    d = json.load(open("results/hive/share/deltas/flywire_s10_A_exit.json"))
    P = json.load(open("results/hive/share/frozen_profiles.json"))["flywire_s10"]["landmarks"]
    dw = np.zeros(d["n_syn"])
    dw[d["idx"]] = d["dw"]
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    b = np.linspace(-1, 0, 41)
    ax.hist(dw[dw < -0.01], bins=b, color=FLY, rwidth=0.86, zorder=3)
    ax.set_yscale("log")
    ax.set_xlabel("relative weight change (-0.5 = half as strong)")
    ax.set_ylabel("synapses (log scale)")
    n = int((dw < -0.01).sum())
    ax.set_title(f"{n:,} of {d['n_syn']:,} connections weakened by over 1%")
    ax.grid(axis="x", visible=False)
    ax = axs[1]
    for i, (k, lab) in enumerate((("exit", "exit\n(trained)"), ("extinguisher", "extinguisher\n(seen, no dopamine)"), ("hazard", "hazard\n(never shown)"))):
        syn, w = np.array(P[k]["syn"]), np.array(P[k]["w"])
        v = float((w * (1 + dw[syn])).sum() / w.sum())
        ax.bar(i, v, 0.36, color=FLY, zorder=3)
        ax.text(i, v - 0.025, f"{v:.2f}", ha="center", va="top", fontsize=12, color="white", fontweight="bold")
    ax.axhline(1, color=INK2, lw=1.5, ls=(0, (6, 4)))
    ax.text(2.45, 1.008, "untrained 1.00", ha="right", va="bottom", fontsize=10.5, color=INK2)
    ax.set_xticks(range(3), ["exit\n(trained)", "extinguisher\n(shown, no dopamine)", "hazard\n(never shown)"])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 1.12)
    ax.set_title("Response left after training (1 = untrained)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    head(fig, "One trained memory: 20 exit trials with dopamine, 20 extinguisher trials without",
         "This is the weight file dog A carries (seed 10). Here learning only weakens synapses.")
    save(fig, "synapse-change")


def sharing():
    rs = rows("results/hive/share/runs.jsonl")
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.7), sharey=True)
    cols = [("B_none", "nothing"), ("B_from_A", "dog A's memory\n(learned the exit)"), ("B_from_C", "dog C's memory\n(learned the extinguisher)")]
    rng = np.random.default_rng(1)
    for ax, w in zip(axs, ("flywire", "shuffled")):
        R = [r for r in rs if r["wiring"] == w]
        for i, (c, _) in enumerate(cols):
            for j, (k, col) in enumerate((("exit", EXIT), ("extinguisher", EXT))):
                v = [r[c][f"{k}_live"] for r in R]
                x = i + (j - 0.5) * 0.34
                ax.scatter(x + rng.uniform(-0.05, 0.05, len(v)), v, s=58, color=col, marker="os"[j], ec="white", lw=1.2, zorder=3)
                ax.plot([x - 0.13, x + 0.13], [np.mean(v)] * 2, color=INK, lw=2, zorder=4)
                ax.text(x, min(v) - 0.022, f"{np.mean(v):.2f}", ha="center", va="top", fontsize=10.5)
        ax.set_xticks(range(3), [t for _, t in cols])
        ax.set_title(WIRE[w][0])
        ax.set_xlim(-0.55, 2.55)
        ax.set_ylim(0.48, 1.05)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("dog B's response\n(1 = untrained, lower = learned)")
    fig.supxlabel("what dog B received from the Hive", fontsize=12, color=INK2)
    fig.legend(handles=[Line2D([], [], color=EXIT, marker="o", ls="", ms=8, label="response to the exit"),
                        Line2D([], [], color=EXT, marker="s", ls="", ms=8, label="response to the extinguisher")],
               loc="lower left", ncol=2, bbox_to_anchor=(0.0, -0.07))
    fig.tight_layout()
    head(fig, "Dog B was never trained. It got dog A's synapse changes and behaves as if it had learned",
         "5 seeds per group, in simulation, measured with fresh spiking trials on dog B's own brain. With shuffled wiring\n"
         "the extinguisher response drops most no matter which memory is sent, so the transfer carries no specific meaning.", 1.04)
    save(fig, "synapse-sharing")


# ------------------------------------------------------------------ circuits on the robot
def fly_eye():
    import cv2
    from flybrain_models.pursuit import PursuitCircuit

    from vdog.hive import detect as D, flyeye as F

    cfg = D.DetectConfig()
    img = cv2.imread("room/print/test_frames/exit_left.jpg")
    prof = F.retina_profiles(img, cfg)["exit"]
    c = PursuitCircuit.from_pack("pursuit", "connectome")
    ext = F.lc10a_drive(c, *prof) - c._bias
    for _ in range(20):
        o = F.step_retina(c, prof, 0.1)
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.9), gridspec_kw={"width_ratios": [1.25, 1.1, 1.1, 0.75]})
    ax = axs[0]
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_axis_off()
    ax.set_title("1. Camera picture")
    deg = np.degrees(prof[0])
    axs[1].fill_between(deg, prof[1], color=EXIT, alpha=0.12, lw=0)
    axs[1].plot(deg, prof[1], color=EXIT, lw=2)
    axs[1].set_title("2. Green in each column")
    axs[1].set_ylabel("share of column (peak = 1)")
    rf, dr = np.degrees(c._rf), ext[c._lc_in]
    axs[2].scatter(rf, dr, s=30, color=FLY, ec="white", lw=0.8, zorder=3)
    axs[2].set_title(f"3. Drive to {len(rf)} LC10a neurons")
    axs[2].set_ylabel("input")
    for a, lim in ((axs[1], 32), (axs[2], 125)):
        a.set_xlim(lim, -lim)
        a.set_xlabel("degrees, left is positive")
        a.set_ylim(-0.03, 1.08)
    # mirror-averaged left and right DNa02, as the circuit's own turn readout uses them
    iL, iR = (np.flatnonzero((np.asarray(c.pack.cell_type).astype(str) == "DNa02") & np.char.startswith(np.char.upper(np.asarray(c.pack.side).astype(str)), k))[0] for k in "LR")
    dn = [1e3 * (0.5 * (c.r[iL] + c.r_mirror[iR]) - 1), 1e3 * (0.5 * (c.r[iR] + c.r_mirror[iL]) - 1)]
    axs[3].bar([0, 1], dn, 0.42, color=FLY, zorder=3)
    axs[3].axhline(0, color=INK2, lw=1)
    for i, v in enumerate(dn):
        axs[3].text(i, v + (0.06 if v >= 0 else -0.06) * max(map(abs, dn)), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=11)
    axs[3].set_xticks([0, 1], ["left", "right"])
    axs[3].set_xlim(-0.6, 1.6)
    axs[3].margins(y=0.25)
    axs[3].set_title("4. DNa02 output")
    axs[3].set_ylabel("change from rest (thousandths)")
    axs[3].grid(axis="x", visible=False)
    fig.tight_layout()
    d = math.degrees(o.turn)
    head(fig, f"From picture to turn: the sign is on the {'left' if d > 0 else 'right'}, so the circuit turns {'left' if d > 0 else 'right'}",
         "A synthetic test frame through the same code the dogs run. The difference between the left and right DNa02 neurons is the turn.")
    save(fig, "fly-eye")


def steering():
    from flybrain_models.pursuit import PursuitCircuit

    B = np.arange(-60, 61, 5)

    def curve(v, seed):
        out = []
        c = PursuitCircuit.from_pack("pursuit", v, seed=seed)
        for b in B:
            c.reset()
            for _ in range(15):
                o = c.step(math.radians(b), 0.1)
            out.append(math.degrees(o.turn))
        return np.array(out)

    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.axhline(0, color="#bdbdbd", lw=0.8)
    ax.axvline(0, color="#bdbdbd", lw=0.8)
    R = np.array([curve("rewired", s) for s in range(10)])
    for r in R:
        ax.plot(B, r, color=SHUF, lw=1, alpha=0.45)
    ax.plot(B, R.mean(0), color=SHUF, lw=2.6)
    C = curve("connectome", 0)
    ax.plot(B, C, color=FLY, lw=2.6, marker="o", ms=6.5, mec="white", mew=1.4)
    ax.set_xlabel("where the target is (degrees, left is positive)")
    ax.set_ylabel("turn command (degrees per second, left is positive)")
    ax.legend(handles=[Line2D([], [], color=FLY, lw=2.6, marker="o", label="FlyWire wiring"),
                       Line2D([], [], color=SHUF, lw=2.6, label="Shuffled wiring: mean of 10 shuffles (thin lines: each one)")], loc="upper left")
    i = list(B).index(30)
    print("steer@30 connectome %.0f rewired mean %.0f, wrong-way shuffles %d/10" % (C[i], R.mean(0)[i], (R[:, i] < 0).sum()))
    head(fig, "The real wiring turns toward the target. Shuffled copies mostly do not",
         "Open loop: target held still for 1.5 s, steady turn command. Shuffling swaps partners and keeps each neuron's number of connections.", 0.9)
    save(fig, "steering-curve")


def depth():
    import cv2

    k = "results/hive/cloud/samples/s003"
    img = cv2.cvtColor(cv2.imread(k + "_frame.jpg"), cv2.COLOR_BGR2RGB)
    d = np.load(k + "_depth.npy").astype(float)
    ob = json.load(open(k + "_obstacle.json"))
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1, 1.12, 0.85]})
    axs[0].imshow(img)
    axs[0].set_title("1. Dog A's camera")
    im = axs[1].imshow(d, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#0e3d7e", "#257de0", "#84b9f3", "#e8f2fe"]))
    axs[1].set_title("2. Estimated distance")
    for a in axs[:2]:
        a.set_axis_off()
    h, w = d.shape
    for x in (w / 3, 2 * w / 3):
        axs[1].axvline(x, color="white", lw=1.5)
    cb = fig.colorbar(im, ax=axs[1], fraction=0.045, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("metres")
    ax = axs[2]
    v = [ob["left_m"], ob["centre_m"], ob["right_m"]]
    ax.bar(range(3), [x or 0 for x in v], 0.4, color=FLY, zorder=3)
    for i, x in enumerate(v):
        ax.text(i, (x or 0) + 0.03, f"{x:.2f} m" if x else "nothing near", ha="center", va="bottom", fontsize=11)
    ax.set_xticks(range(3), ["left", "centre", "right"])
    ax.set_title("3. Nearest obstacle")
    ax.set_ylabel("metres")
    ax.set_ylim(0, max(x or 0 for x in v) * 1.25)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    head(fig, "One ordinary camera becomes a distance sensor",
         "A real frame from the robot's camera. Depth Anything V2 (a standard network, not a fly circuit) estimates metres; three numbers go to the fly reflex.")
    save(fig, "depth")


def obstacle():
    lines = [x for x in open("results/hive/obstacle/table.md") if x.startswith("| ") and "avoider" not in x]
    T = {c[0]: c[1:] for c in ([p.strip() for p in x.strip().strip("|").split("|")] for x in lines)}
    order = [("fly", "Fly escape circuit (used on the dogs)", FLY), ("threshold", "Plain 0.45 m threshold (baseline)", BASE),
             ("fly (no mirror)", "Fly circuit without left-right averaging", "#84b9f3"), ("rewired", "Shuffled wiring", SHUF)]
    fig, ax = plt.subplots(figsize=(10.5, 3.2))
    for i, (k, lab, col) in enumerate(order):
        v = float(T[k][0].strip("%"))
        ax.barh(i, v, 0.46, color=col, zorder=3)
        ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=12)
    ax.set_yticks(range(4), [o[1] for o in order], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("share of approaches stopped before 0.3 m")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    head(fig, "Obstacle reflex: the fly circuit stops in time in 99% of approaches",
         "72 simulated approaches per row at 0.1 to 0.4 m/s, with noise and dropouts modelled on the real depth readings.", 0.9)
    save(fig, "obstacle-eval")


def wiring():
    from flybrain_data import load_pack, make_control

    pk = load_pack("pursuit")
    order = ["LC10a", "TuTuAa", "AOTU041", "AOTU019", "AOTU025"]
    ct = np.asarray(pk.cell_type).astype(str)
    side = np.asarray(pk.side).astype(str)
    rest = [t for t in dict.fromkeys(ct) if t not in order + ["DNa02"]]
    types = order + rest + ["DNa02"]
    idx = [i for t in types for s in ("left", "right") for i in np.flatnonzero((ct == t) & (np.char.startswith(side, s[0]) | np.char.startswith(side, s[0].upper())))]
    if len(idx) < len(ct):
        idx = list(np.argsort([types.index(t) for t in ct], kind="stable"))
    groups = [(t, s) for t in types for s in ("L", "R")]
    lab = {g: [i for i in range(len(ct)) if ct[i] == g[0] and side[i].upper().startswith(g[1])] for g in groups}
    groups = [g for g in groups if lab[g]]

    def mat(p):
        W = np.asarray(p.W.todense() if hasattr(p.W, "todense") else p.W, float)
        return np.array([[W[np.ix_(lab[b], lab[a])].sum() for a in groups] for b in groups])

    A, S = mat(pk), mat(make_control(pk, "rewired", seed=0))
    lim = np.percentile(np.abs(A[A != 0]), 88)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#ec4647", "#efefef", "#257de0"])
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.6))
    names = [f"{t} {s}" for t, s in groups]
    for ax, M, t in ((axs[0], A, "FlyWire wiring"), (axs[1], S, "Shuffled wiring")):
        im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim)
        ax.set_xticks(range(len(names)), names, rotation=90, fontsize=10)
        ax.set_yticks(range(len(names)), names, fontsize=10)
        ax.set_title(t)
        ax.set_xlabel("from")
        ax.set_ylabel("to")
        ax.grid(False)
        ax.set_xticks(np.arange(-0.5, len(names)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
        ax.grid(which="minor", color="white", lw=1.5)
        ax.tick_params(which="both", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    cb = fig.colorbar(im, ax=axs, fraction=0.02, pad=0.02, extend="both")
    cb.outline.set_visible(False)
    cb.set_label("signed synapse count (blue excites, red inhibits)")
    head(fig, f"The pursuit circuit: {len(ct)} real neurons, grouped by cell type and side",
         "Every cell sums the synapses from one group to another. In the real circuit the left and right eye stay separate; shuffling mixes them.")
    save(fig, "pursuit-wiring")


# ------------------------------------------------------------------ missions
def mission():
    T = {d: rows(f"results/hive/missions/node_{d}_20261205_150858.jsonl") for d in "AB"}
    ca, cb = FLY, SHUF
    fig, axs = plt.subplots(1, 2, figsize=(14.5, 6), gridspec_kw={"width_ratios": [1, 1.35]})
    ax = axs[0]
    ev = next(e for r in T["A"] for e in r.get("events", []) if e["confirmed"])
    t_conf = next(r["t"] for r in T["A"] if any(e["confirmed"] for e in r.get("events", [])))
    stop = {}
    for d, c in (("A", ca), ("B", cb)):
        R = T[d]
        i_stop = next(i for i, r in enumerate(R) if r["state"] == "stop")
        i_go = next(i for i, r in enumerate(R) if r["t"] >= t_conf)
        stop[d] = R[i_stop]
        x, y = [r["x"] for r in R], [r["y"] for r in R]
        ax.plot(x[:i_go], y[:i_go], color=c, lw=2, alpha=0.4)
        ax.plot(x[i_go:i_stop + 1], y[i_go:i_stop + 1], color=c, lw=3.4)
        ax.scatter([x[0]], [y[0]], s=90, fc="white", ec=c, lw=2, zorder=4)
        ax.scatter([x[i_stop]], [y[i_stop]], s=120, color=c, ec="white", lw=1.5, zorder=5)
    ax.add_patch(plt.Circle((ev["x"], ev["y"]), 0.6, fill=False, ls=(0, (5, 4)), color=INK2, lw=1.2))
    ax.scatter([ev["x"]], [ev["y"]], s=230, marker="s", color=EXIT, ec="white", lw=1.5, zorder=6)
    ax.annotate("exit pin", (ev["x"], ev["y"]), (1.62, 1.62), fontsize=12, va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax.text(T["A"][0]["x"] + 0.1, 0.45, "dog A starts\n(has the camera)", fontsize=11, va="center")
    ax.text(T["B"][0]["x"] + 0.1, 0.36, "dog B starts\n(blind)", fontsize=11, va="center")
    ax.annotate("A stops", (stop["A"]["x"], stop["A"]["y"]), (0.1, 0.3), fontsize=11, arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax.annotate("B stops", (stop["B"]["x"], stop["B"]["y"]), (0.08, 2.38), fontsize=11, arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)
    ax.set_aspect("equal")
    ax.set_xlabel("metres")
    ax.set_ylabel("metres")
    ax.set_title("Where they went (their own position estimates)")
    ax = axs[1]
    kinds = {"explore": ("exploring", "#9dc8f7"), "turn": ("exploring", "#9dc8f7"), "search": ("looking for a lost target", "#f2a600"),
             "approach": ("chasing something it sees", "#6a4ce2"), "backoff": ("backing off", "#b5b5b5"), "wait": ("walking to the shared pin", EXIT),
             "go": ("walking to the shared pin", EXIT), "stop": ("arrived", INK)}
    for row, d in enumerate("AB"):
        R = T[d]
        t_stop = next(r["t"] for r in R if r["state"] == "stop")
        i = 0
        while i < len(R) and R[i]["t"] <= t_stop + 1.5:
            j = i
            while j + 1 < len(R) and kinds[R[j + 1]["state"]] == kinds[R[i]["state"]]:
                j += 1
            e = min(R[j]["t"], t_stop + 1.5)
            ax.barh(row, e - R[i]["t"] + 0.1, 0.34, left=R[i]["t"], color=kinds[R[i]["state"]][1], zorder=3)
            i = j + 1
        av = [r["t"] for r in R if r.get("avoid") and r["t"] <= t_stop]
        ax.scatter(av, [row - 0.3] * len(av), marker="v", s=60, color=EXT, zorder=4)
        ax.text(t_stop + 2, row, f"arrived\n{t_stop:.0f} s", va="center", fontsize=11.5)
    ax.axvline(t_conf, color=INK2, lw=1.5, ls=(0, (6, 4)))
    ax.text(t_conf - 0.8, 0.5, f"{t_conf:.0f} s: dog A pins the exit,\nboth dogs change course", ha="right", va="center", fontsize=11.5)
    ax.set_yticks([0, 1], ["Dog A", "Dog B"], color=INK)
    ax.set_ylim(1.5, -0.6)
    ax.set_xlim(0, 94)
    ax.set_xlabel("seconds")
    ax.set_title("What they were doing")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    uniq = dict.fromkeys(kinds.values())
    ax.legend(handles=[Patch(color=c, label=l) for l, c in uniq] + [Line2D([], [], color=EXT, marker="v", ls="", ms=8, label="fly escape reflex fired")],
              loc="upper left", bbox_to_anchor=(-0.02, -0.14), ncol=3, fontsize=10.5, columnspacing=1.2)
    fig.tight_layout()
    head(fig, "A real run: the blind dog walks to an exit only the other dog has seen",
         "Recorded logs, 5 December 2026, 15:08. Two Bittle X robots on carpet; the exit was a green object. The dashed circle is the 0.6 m arrival radius.")
    save(fig, "real-mission")


def two_dogs():
    R = [r for r in json.load(open("results/hive/twodog/results.json"))["rows"] if r["brain"] == "connectome" and r["pose_heading"] == "gyro"]
    one, two = (next(r for r in R if r["n_dogs"] == n) for n in (1, 2))
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.7))
    for ax, key, ttl, f, scale in ((axs[0], "found", "Landmarks found (of 4)", "{:.1f}", 1), (axs[1], "true_explored_frac", "Room covered", "{:.0f}%", 100),
                                   (axs[2], "false", "False landmarks", "{:.1f}", 1)):
        for i, r in enumerate((one, two)):
            m, s = (v * scale for v in r[key])
            ax.bar(i, m, 0.36, color=FLY, zorder=3)
            ax.plot([i, i], [m - s, m + s], color=INK, lw=1.2, zorder=4)
            ax.text(i, m + s + 0.03 * ax.get_ylim()[1], f.format(m), ha="center", va="bottom", fontsize=12)
        ax.set_xticks([0, 1], ["one dog", "two dogs"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(ttl)
        ax.margins(y=0.2)
        ax.set_ylim(0, None)
        if scale == 1:
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    head(fig, "Two dogs cover twice the room, and also report more false landmarks",
         "Simulation, 90 seconds, 3 seeds, 8 x 6 m room with 2 exits and 2 extinguishers. Lines show one standard deviation.")
    save(fig, "two-dogs")


ALL = [patterns, curves, controls, threat_values, synapses, sharing, fly_eye, steering, depth, obstacle, wiring, mission, two_dogs]
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    want = set(sys.argv[1:])
    for fn in ALL:
        if not want or fn.__name__ in want:
            fn()
