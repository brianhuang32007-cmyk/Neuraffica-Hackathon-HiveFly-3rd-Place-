"""RoomMemoryDAN demo: reinforcement via safe-channel DANs (PAM12-14), readout at
the flywire-defined MBONs those DANs innervate. 20 safe(p0) + 20 threat(p1).
Usage: .venv/bin/python scripts/brain_dan_demo.py [--workers 2]
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def run(args):
    wiring, condition, seed, pairs = args
    from vdog.brain_dan import RoomMemoryDAN
    t0 = time.time()
    m = RoomMemoryDAN(wiring=wiring, condition=condition, seed=seed)
    m.calibrate()
    for _ in range(pairs):
        m.present(0, "safe")
        m.present(1, "threat")
    tv0, tv1 = m.threat_value(0), m.threat_value(1)
    return dict(wiring=wiring, condition=condition, seed=seed, tv0=tv0, tv1=tv1, gap=tv1 - tv0,
                wr0=m.weight_ratio(0), wr1=m.weight_ratio(1),
                wa0=m.weight_ratio_all(0), wa1=m.weight_ratio_all(1),
                n0=m.readout_synapses(0), n1=m.readout_synapses(1), wall=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--pairs", type=int, default=20)
    a = ap.parse_args()
    jobs = [(w, c, 0, a.pairs) for w in ("flywire", "shuffled", "random") for c in ("plastic", "unpaired")]
    jobs.insert(1, ("flywire", "plasticity_off", 0, a.pairs))
    jobs += [(w, "plastic", s, a.pairs) for s in (1, 2) for w in ("flywire", "shuffled", "random")]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run, jobs))
    print("tv = threat_value at fixed flywire readout MBONs; gap = tv_p1 - tv_p0; wr = weight ratio "
          "(readout MBONs), wr_all = all MBONs; nsyn = recruited KC synapses onto readout MBONs")
    print(f"{'wiring':9} {'condition':15} {'seed':>4} {'tv_p0':>6} {'tv_p1':>6} {'gap':>6} {'wr_p0':>6} "
          f"{'wr_p1':>6} {'wrA_p0':>6} {'wrA_p1':>6} {'nsyn0':>5} {'nsyn1':>5} {'wall_s':>6}")
    for r in rows:
        print(f"{r['wiring']:9} {r['condition']:15} {r['seed']:4d} {r['tv0']:6.3f} {r['tv1']:6.3f} {r['gap']:6.3f} "
              f"{r['wr0']:6.3f} {r['wr1']:6.3f} {r['wa0']:6.3f} {r['wa1']:6.3f} {r['n0']:5d} {r['n1']:5d} {r['wall']:6.0f}")


if __name__ == "__main__":
    main()
