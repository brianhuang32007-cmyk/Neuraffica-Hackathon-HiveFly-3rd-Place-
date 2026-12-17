"""RoomMemory demo: wiring x condition, seed 0.

20 "safe" presentations of pattern 0 interleaved with 20 "threat" presentations
of pattern 1, then threat_value (profile drive ratio), weight_ratio and gate for
both. Usage: .venv/bin/python scripts/brain_demo.py [--workers 5] [--pairs 20]
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def run(args):
    wiring, condition, seed, pairs = args
    from vdog.brain import RoomMemory
    t0 = time.time()
    m = RoomMemory(wiring=wiring, condition=condition, seed=seed)
    m.calibrate()
    t1 = time.time()
    for _ in range(pairs):
        m.present(0, "safe")
        m.present(1, "threat")
    t2 = time.time()
    return dict(wiring=wiring, condition=condition,
                tv0=m.threat_value(0), tv1=m.threat_value(1),
                wr0=m.weight_ratio(0), wr1=m.weight_ratio(1),
                g0=m.gate(0), g1=m.gate(1), wr_other=sum(m.weight_ratio(p) for p in range(2, 6)) / 4,
                setup_s=t1 - t0, train_s=t2 - t1, wall_per_trial=(t2 - t1) / (2 * pairs),
                sim_s=m.sim_seconds())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--pairs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    jobs = [(w, c, a.seed, a.pairs) for w in ("flywire", "shuffled", "random")
            for c in ("plastic", "plasticity_off", "unpaired")]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run, jobs))
    print(f"seed {a.seed}, {a.pairs} safe(p0) + {a.pairs} threat(p1) trials; "
          "tv = threat_value, wr = weight_ratio, p0 = paired/safe, p1 = unpaired/threat")
    hdr = (f"{'wiring':9} {'condition':15} {'tv_p0':>6} {'tv_p1':>6} {'wr_p0':>6} {'wr_p1':>6} "
           f"{'wr_2-5':>6} {'gate0':>6} {'gate1':>6} {'setup_s':>7} {'train_s':>7} {'s/trial':>7} {'sim_s':>6}")
    print(hdr)
    for r in rows:
        print(f"{r['wiring']:9} {r['condition']:15} {r['tv0']:6.3f} {r['tv1']:6.3f} {r['wr0']:6.3f} "
              f"{r['wr1']:6.3f} {r['wr_other']:6.3f} {r['g0']:6.2f} {r['g1']:6.2f} {r['setup_s']:7.1f} "
              f"{r['train_s']:7.1f} {r['wall_per_trial']:7.2f} {r['sim_s']:6.1f}")


if __name__ == "__main__":
    main()
