"""Two scripted fake dogs for demoing / testing the HiveFly map (no robot, no camera).

    PYTHONPATH=. .venv/bin/python scripts/hive_fake_dogs.py [--hive http://127.0.0.1:8800]
        [--duration 60] [--speed 1] [--no-reset] [--seed 0]

Dog A walks a loop of the west half of the default 8 x 6 m room, dog B the east half. They post
poses at 10 Hz, noisy sightings of 2 exits and 2 extinguishers when within ~2.2 m, and a learned
synapse delta the first time each dog is sure about a landmark kind. `--speed 5` runs 5x faster.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time

from vdog.hive.client import HiveClient

TRUE_LANDMARKS = [
    ("exit", 0.12, 4.6),
    ("exit", 7.88, 3.0),
    ("extinguisher", 3.0, 5.85),
    ("extinguisher", 4.2, 0.15),
]
LOOPS = {
    "A": [(1.0, 1.0), (3.6, 1.0), (3.6, 5.2), (0.6, 5.2), (0.6, 1.6), (1.0, 1.0)],
    "B": [(7.0, 1.0), (7.0, 3.4), (7.2, 5.3), (4.0, 5.3), (4.0, 3.0), (4.6, 0.6), (7.0, 1.0)],
}
SPEED_MPS = 0.32
SEE_RANGE_M = 2.2


class FakeDog:
    def __init__(self, name, client, rng):
        self.name, self.c, self.rng = name, client, rng
        self.wps = LOOPS[name]
        self.seg = 0
        self.x, self.y = self.wps[0]
        self.heading = 90.0
        self.battery = 7.6
        self.sure = {}        # kind -> sightings count by this dog
        self.pushed = set()   # kinds this dog already pushed synapses for
        self.n_sightings = 0

    def step(self, dt):
        tx, ty = self.wps[self.seg + 1]
        dx, dy = tx - self.x, ty - self.y
        d = math.hypot(dx, dy)
        move = SPEED_MPS * dt
        if d <= move:
            self.x, self.y = tx, ty
            self.seg = (self.seg + 1) % (len(self.wps) - 1)
        else:
            self.x += dx / d * move
            self.y += dy / d * move
        want = math.degrees(math.atan2(dy, dx)) if d > 1e-6 else self.heading
        err = (want - self.heading + 180) % 360 - 180
        self.heading = (self.heading + max(-90 * dt * 4, min(90 * dt * 4, err))) % 360
        self.battery = max(6.8, self.battery - 0.0004 * dt)

    def report(self, sim_dt):
        hj = self.heading + self.rng.gauss(0, 1.5)
        self.c.pose(self.x, self.y, hj, heading_gyro_deg=hj + self.rng.gauss(0, 2), gait="wkF",
                    battery_v=round(self.battery, 2))
        for kind, lx, ly in TRUE_LANDMARKS:
            r = math.hypot(lx - self.x, ly - self.y)
            if r > SEE_RANGE_M or self.rng.random() > 0.9 * sim_dt:  # ~0.9 sightings/s when in range
                continue
            sig = 0.06 + 0.06 * r
            ox, oy = lx + self.rng.gauss(0, sig), ly + self.rng.gauss(0, sig)
            bearing = (math.degrees(math.atan2(ly - self.y, lx - self.x)) - self.heading + 180) % 360 - 180
            conf = max(0.25, min(0.95, 0.95 - 0.2 * r + self.rng.gauss(0, 0.05)))
            self.c.sighting(kind, round(ox, 3), round(oy, 3), confidence=round(conf, 3),
                            bearing_deg=round(bearing, 1), range_m=round(r, 2))
            self.n_sightings += 1
            self.sure[kind] = self.sure.get(kind, 0) + 1
            if self.sure[kind] >= 3 and kind not in self.pushed:
                self.pushed.add(kind)
                n = self.rng.randint(900, 1600)
                idx = sorted(self.rng.sample(range(0, 140_000), n))
                dw = [round(self.rng.uniform(-0.05, 0.08), 4) for _ in idx]
                self.c.push_synapses(label=kind, pattern=self.rng.randint(0, 2**31 - 1), idx=idx, dw=dw,
                                     wiring="flywire", meta={"source": "hive_fake_dogs", "kc": "MB"})
                print(f"[fake] dog {self.name} learned {kind.upper()} -> pushed {n} synapse changes")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hive", default="http://127.0.0.1:8800")
    ap.add_argument("--duration", type=float, default=60.0, help="simulated seconds")
    ap.add_argument("--speed", type=float, default=1.0, help="sim-time speed-up factor")
    ap.add_argument("--no-reset", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = random.Random(a.seed)
    dogs = [FakeDog(n, HiveClient(a.hive, n, timeout=0.5), rng) for n in ("A", "B")]
    if not a.no_reset:
        dogs[0].c.reset()
    tick = 0.1                      # wall seconds per step (10 Hz)
    sim_dt = tick * a.speed
    steps = int(a.duration / sim_dt)
    t0 = time.time()
    for k in range(steps):
        for d in dogs:
            d.step(sim_dt)
            d.report(sim_dt)
        for d in dogs:              # each dog pulls the other's learned weights, as a node would
            d.c.pull_synapses()
        sleep = t0 + (k + 1) * tick - time.time()
        if sleep > 0:
            time.sleep(sleep)
    st = dogs[0].c.state()
    if st:
        s = st["stats"]
        print(f"[fake] done: {s['landmarks']} landmarks {s['by_kind']}, explored {100 * s['explored_frac']:.0f}%, "
              f"sightings {s['sightings_per_dog']}, synapse transfers {s['synapse_transfers']}")
    else:
        print("[fake] done (hive unreachable)", file=sys.stderr)


if __name__ == "__main__":
    main()
