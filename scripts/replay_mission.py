"""Replay a recorded robot mission into a running Hive, so you can watch it without any robots.

    PYTHONPATH=. .venv/bin/python -m vdog.hive.server --state ''          # terminal 1
    PYTHONPATH=. .venv/bin/python scripts/replay_mission.py --speed 2     # terminal 2
    open http://127.0.0.1:8800/

The default traces are the 15:08 run of 5 December 2026 on the two real dogs. Poses and sightings
are posted exactly as the dogs logged them; a visit is posted when a dog's log says it stopped.
"""
from __future__ import annotations

import argparse
import json
import math
import time

from vdog.hive.client import HiveClient

RUN = "results/hive/missions/node_{dog}_20261205_150858.jsonl"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hive", default="http://127.0.0.1:8800")
    p.add_argument("--traces", nargs="+", default=[RUN.format(dog="A"), RUN.format(dog="B")],
                   help="one node_<dog>_*.jsonl per dog, in the order given by --dogs")
    p.add_argument("--dogs", default="AB")
    p.add_argument("--speed", type=float, default=1.0, help="2 = twice as fast as it happened")
    p.add_argument("--until", type=float, default=1e9, help="stop at this mission second")
    a = p.parse_args(argv)

    clients = {d: HiveClient(a.hive, d, timeout=2.0) for d in a.dogs}
    if clients[a.dogs[0]].state() is None:
        print(f"no Hive at {a.hive}: start it with  python -m vdog.hive.server --state ''")
        return 1
    recs = []
    for dog, path in zip(a.dogs, a.traces):
        stopped = False
        with open(path) as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                first_stop = r["state"] == "stop" and not stopped
                stopped |= first_stop
                if i % 2 == 0 or r.get("events") or first_stop:  # poses at 5 Hz, like the node
                    recs.append((r["t"], dog, r, first_stop))
    recs.sort(key=lambda x: x[0])

    clients[a.dogs[0]].reset()
    t0 = time.monotonic()
    for t, dog, r, first_stop in recs:
        if t > a.until:
            break
        time.sleep(max(0.0, t / a.speed - (time.monotonic() - t0)))
        c = clients[dog]
        c.pose(r["x"], r["y"], r["h"], heading_gyro_deg=r["h_gyro"], gait=r["gait"], role="scout")
        for e in r.get("events", []):
            c.sighting(e["kind"], e["x"], e["y"], confidence=e["confidence"], bearing_deg=e["bearing_deg"],
                       range_m=e["range_m"])
            print(f"{t:6.1f}s  dog {dog} {'CONFIRMED' if e['confirmed'] else 'saw'} {e['kind']} "
                  f"at ({e['x']:.2f}, {e['y']:.2f})", flush=True)
        for v in r.get("avoid", []):
            print(f"{t:6.1f}s  dog {dog} fly escape reflex: {v['min_m']} m, turns {v['avoid']}", flush=True)
        if first_stop:
            exits = [m for m in (c.state() or {}).get("landmarks", []) if m["kind"] == "exit" and m["confidence"] >= 0.2]
            if exits:
                lm = min(exits, key=lambda m: math.hypot(m["x"] - r["x"], m["y"] - r["y"]))
                c.visit(lm["id"])
                print(f"{t:6.1f}s  dog {dog} ARRIVED at exit {lm['id']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
