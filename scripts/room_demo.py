"""Room demo: each reflex, ungated vs oracle-gated, on 300 episodes from Room(seed=0).

Usage: .venv/bin/python scripts/room_demo.py [--n 300] [--seed 0]
Prints the table and per-pattern trigger rates; saves results/room_demo.png and
results/room_layout.png.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vdog.episodes import N_PATTERNS, PATTERNS, classifier_accuracy  # noqa: E402
from vdog.reflex import REFLEXES, make_reflex, run_reflex  # noqa: E402
from vdog.room import Room, render_room  # noqa: E402


def _job(args):
    name, seed, n, gated = args
    room = Room(seed)
    eps = room.sample(n, np.random.default_rng(seed + 1))
    gates = room.oracle_gates() if gated else {}
    m = make_reflex(name)
    rows = [(e.pattern, e.threat, run_reflex(m, e, gates.get(e.pattern, 1.0))) for e in eps]
    return name, gated, rows


def summarise(rows):
    thr = [r for _, t, r in rows if t]
    hits = [r for r in thr if r["hit"]]
    secs = sum(r["scored_s"] for _, _, r in rows)
    return {
        "catch_rate": len(hits) / len(thr) if thr else float("nan"),
        "false_alarms_per_min": sum(r["n_false_alarms"] for _, _, r in rows) / (secs / 60),
        "reaction_ms": float(np.mean([r["reaction_ms"] for r in hits])) if hits else float("nan"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    room = Room.from_rectangle(8.0, 6.0, boxes=[(0.5, 4.5, 3.0, 5.5), (5.5, 0.5, 7.5, 1.5)],
                               seed=a.seed)
    print(room)
    for p in range(N_PATTERNS):
        print(f"  {p} {PATTERNS[p]['name']:<22} {PATTERNS[p]['kind']:<10} side {PATTERNS[p]['side']:+d}"
              f" {PATTERNS[p]['speed'][0]:.2f}-{PATTERNS[p]['speed'][1]:.2f} m/s"
              f"  freq {room.freq[p]:.2f}  {'harmless' if p in room.harmless else ('threat' if room.freq[p] else 'absent')}")
    jobs = [(name, a.seed, a.n, g) for name in REFLEXES for g in (False, True)]
    with ProcessPoolExecutor(max_workers=min(10, len(jobs))) as ex:
        res = {(n, g): rows for n, g, rows in ex.map(_job, jobs)}

    print(f"\n{a.n} episodes, Room(seed={a.seed}); oracle gate = x3 threshold on harmless patterns")
    print(f"{'reflex':<10}{'catch':>8}{'FA/min':>9}{'react ms':>10}  |{'catch':>8}{'FA/min':>9}"
          f"{'react ms':>10}   (ungated | oracle-gated)")
    table = {}
    for name in REFLEXES:
        u, o = summarise(res[(name, False)]), summarise(res[(name, True)])
        table[name] = (u, o)
        print(f"{name:<10}{u['catch_rate']:>8.2f}{u['false_alarms_per_min']:>9.2f}"
              f"{u['reaction_ms']:>10.0f}  |{o['catch_rate']:>8.2f}"
              f"{o['false_alarms_per_min']:>9.2f}{o['reaction_ms']:>10.0f}")

    print("\nper-pattern trigger rate, ungated (fraction of episodes with any scored trigger)")
    print(f"{'reflex':<10}" + "".join(f"{p:>7}" for p in range(N_PATTERNS)))
    for name in REFLEXES:
        rows = res[(name, False)]
        cells = []
        for p in range(N_PATTERNS):
            sel = [r["triggered"] for q, _, r in rows if q == p]
            cells.append(f"{np.mean(sel):>7.2f}" if sel else f"{'-':>7}")
        print(f"{name:<10}" + "".join(cells))
    acc = classifier_accuracy()
    print(f"\nclassify_pattern accuracy (first 150 ms, 300 held-out episodes): {acc:.3f}")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    render_room(room, str(out / "room_layout.png"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(REFLEXES))
    for ax, key, lab in ((axs[0], "catch_rate", "catch rate"),
                         (axs[1], "false_alarms_per_min", "false alarms / min")):
        ax.bar(x - 0.2, [table[n][0][key] for n in REFLEXES], 0.4, label="ungated", color="#999")
        ax.bar(x + 0.2, [table[n][1][key] for n in REFLEXES], 0.4, label="oracle gate",
               color="#1f4e8c")
        ax.set_xticks(x, REFLEXES)
        ax.set_ylabel(lab)
    axs[0].legend(frameon=False)
    fig.suptitle(f"Room(seed={a.seed}), {a.n} episodes: ungated vs oracle-gated reflexes")
    fig.tight_layout()
    fig.savefig(out / "room_demo.png", dpi=130)
    print(f"saved {out / 'room_demo.png'} and {out / 'room_layout.png'}")


if __name__ == "__main__":
    main()
