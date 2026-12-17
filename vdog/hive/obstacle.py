"""Camera-only obstacle avoidance: monocular depth (scripts/depth_cloud.py GET /obstacle) ->
left/right proximity -> the fly looming-escape circuit (LC4/LPLC2 -> giant fibre) -> avoid action.

ObstacleSense polls /obstacle in a daemon thread; ``latest()`` never blocks and returns None when
the reading is older than ``stale_s`` or the service is down. Avoiders share one interface:
``step(reading, dt) -> None | {"action":"avoid","turn":"left"|"right","drive":..,"min_m":..}``.
"""
from __future__ import annotations

import threading
import time

import requests

NEAR_M, FAR_M = 0.25, 1.2  # proximity 1 at <= NEAR_M, 0 at >= FAR_M


def proximity(d) -> float:
    if d is None:
        return 0.0
    return float(min(1.0, max(0.0, (FAR_M - float(d)) / (FAR_M - NEAR_M))))


def side_proximity(r: dict) -> tuple[float, float]:
    """Centre third contributes to both sides."""
    pc = proximity(r.get("centre_m"))
    return max(proximity(r.get("left_m")), pc), max(proximity(r.get("right_m")), pc)


def _min_m(r):
    v = [r.get(k) for k in ("left_m", "centre_m", "right_m") if r.get(k) is not None]
    return min(v) if v else None


def _turn_away(r) -> str:
    """Turn away from the nearer side (missing = far); a centre-only obstacle turns left."""
    big = 9.0
    lm = r.get("left_m") if r.get("left_m") is not None else big
    rm = r.get("right_m") if r.get("right_m") is not None else big
    return "right" if lm < rm else "left"


class ObstacleSense:
    def __init__(self, url: str, timeout: float = 0.25, stale_s: float = 1.5, period_s: float = 0.1):
        self.url = url.rstrip("/")
        if not self.url.endswith("/obstacle"):
            self.url += "/obstacle"
        self.timeout, self.stale_s, self.period_s = timeout, stale_s, period_s
        self._lock = threading.Lock()
        self._last = None  # (monotonic receive time adjusted by age, dict)
        self._stop = threading.Event()
        self.n_ok = self.n_err = 0
        self._th = threading.Thread(target=self._run, daemon=True, name="obstacle-sense")
        self._th.start()

    def _run(self):
        s = requests.Session()
        while not self._stop.is_set():
            try:
                j = s.get(self.url, timeout=self.timeout).json()
                age = j.get("age_s")
                if j.get("ok") and age is not None:
                    with self._lock:
                        self._last = (time.monotonic() - float(age), j)
                    self.n_ok += 1
            except Exception:
                self.n_err += 1
            self._stop.wait(self.period_s)

    def latest(self):
        with self._lock:
            last = self._last
        if last is None or time.monotonic() - last[0] > self.stale_s:
            return None
        return last[1]

    def close(self):
        self._stop.set()


class ThresholdAvoider:
    name = "threshold"

    def __init__(self, min_m: float = 0.45):
        self.min_m = min_m
        self.drive = 0.0
        self._above = False

    def step(self, r, dt):
        if not r:
            return None
        m = _min_m(r)
        self.drive = 0.0 if m is None else self.min_m / max(m, 1e-3)
        hit = m is not None and m < self.min_m
        fire, self._above = hit and not self._above, hit
        if not fire:
            return None
        return {"action": "avoid", "turn": _turn_away(r), "drive": round(self.drive, 3), "min_m": m}


class FlyAvoider:
    """Proximity -> EscapeCircuit (FlyWire 'escape' pack). The circuit was fitted for an IR
    sensor and its right GF threshold is ~4x the left, so by default it is run mirror-averaged
    (as the kit's pursuit model does): a second instance gets swapped inputs and the drive is
    the mean of the two instances' drives, the side the mean of side and -side_mirror."""

    # The circuit was fitted on fast IR hand sweeps (V_REF 5 prox/s, trigger at normalised GF
    # drive 1). On depth-camera proximity at walking speeds (0.1-0.4 m/s) it never reaches 1
    # (measured: mirror-averaged drive saturates at ~0.47 at 0.2 m; unmirrored the left GF stays
    # at 0). So the trigger level on the mirror-averaged drive is re-set to TRIGGER (one scalar).
    TRIGGER = 0.3

    def __init__(self, variant: str = "connectome", seed: int = 0, mirror: bool = True,
                 trigger: float | None = None):
        from flybrain_models.escape import EscapeCircuit
        try:  # a 351-neuron matvec: multithreaded BLAS makes each step ~1000x slower (measured)
            from threadpoolctl import threadpool_limits
            threadpool_limits(1)
        except Exception:
            pass
        self.name = "fly" if variant == "connectome" else variant
        self.a = EscapeCircuit.from_pack("escape", variant, seed=seed)
        self.b = EscapeCircuit.from_pack("escape", variant, seed=seed) if mirror else None
        self.drive = self.gf_left = self.gf_right = 0.0
        self._above = False
        self._t = 0.0
        self._last_fire = -1e9
        self.refractory_s = 1.0
        self.trigger = self.TRIGGER if trigger is None else trigger

    def step(self, r, dt):
        if not r:
            pl = pr = 0.0
        else:
            pl, pr = side_proximity(r)
        oa = self.a.step(pl, pr, dt)
        if self.b is None:
            drive, side = oa.drive, oa.side
            self.gf_left, self.gf_right = oa.gf_left, oa.gf_right
        else:
            ob = self.b.step(pr, pl, dt)
            drive = 0.5 * (oa.drive + ob.drive)
            side = oa.side - ob.side  # >0 threat on the left
            self.gf_left = 0.5 * (oa.gf_left + ob.gf_right)
            self.gf_right = 0.5 * (oa.gf_right + ob.gf_left)
        self.drive = drive
        self._t += dt
        above = drive >= self.trigger
        fire = above and not self._above and self._t - self._last_fire >= self.refractory_s
        self._above = above
        if not fire or not r:
            return None
        self._last_fire = self._t
        if side > 0:
            turn = "right"
        elif side < 0:
            turn = "left"
        else:
            turn = _turn_away(r)
        return {"action": "avoid", "turn": turn, "drive": round(float(drive), 3), "min_m": _min_m(r)}


def make_avoider(kind: str):
    if kind == "threshold":
        return ThresholdAvoider()
    if kind == "rewired":
        return FlyAvoider("rewired", seed=1)
    return FlyAvoider("connectome")


class AvoidManeuver:
    """Stop, back up (bkF) ~back_s, turn in place away (vtL/vtR) for the rest of total_s."""

    def __init__(self, total_s: float = 2.5, back_s: float = 1.0, stop_s: float = 0.2):
        self.total_s, self.back_s, self.stop_s = total_s, back_s, stop_s
        self.until = -1.0
        self.start = 0.0
        self.turn = "left"

    def begin(self, now, turn):
        self.start, self.until, self.turn = now, now + self.total_s, turn

    def active(self, now) -> bool:
        return now < self.until

    def gait(self, now) -> str:
        e = now - self.start
        if e < self.stop_s:
            return "up"
        if e < self.stop_s + self.back_s:
            return "bkF"
        return "vtR" if self.turn == "right" else "vtL"


class AvoidHook:
    """The node's one hook: ``gait = hook.tick(now, dt, gait, legs)``. Reads the latest
    obstacle reading, steps the avoider, and while a manoeuvre runs overrides the brain's gait
    (phase changes bypass Legs.min_gait_s so stop -> bkF -> turn happen on time; whether legs
    actually move stays gated by Legs.send exactly as before). ``events`` collects AVOID records
    for the JSONL trace (drained by the node each tick)."""

    def __init__(self, url, kind="fly", quiet=False, sense=None, maneuver=None):
        self.sense = sense or ObstacleSense(url)
        self.avoider = make_avoider(kind)
        self.man = maneuver or AvoidManeuver()
        self.quiet = quiet
        self.events: list = []
        self.n_avoid = 0

    def tick(self, now, dt, gait, legs):
        r = self.sense.latest()
        act = self.avoider.step(r, dt) if dt > 0 else None
        if act and not self.man.active(now):
            self.man.begin(now, act["turn"])
            self.n_avoid += 1
            ev = {"t": round(now, 3), "avoid": act["turn"], "drive": act["drive"], "min_m": act["min_m"],
                  "left_m": r.get("left_m"), "centre_m": r.get("centre_m"), "right_m": r.get("right_m"),
                  "avoider": self.avoider.name}
            self.events.append(ev)
            print(f"{now:6.1f}s  AVOID turn {act['turn']}  L/C/R {r.get('left_m')}/{r.get('centre_m')}/"
                  f"{r.get('right_m')} m  min {act['min_m']} m  drive {act['drive']:.2f} ({self.avoider.name})",
                  flush=True)
        if not self.man.active(now):
            return gait
        g = self.man.gait(now)
        if g != legs.current:
            legs.since = -1e9
        return g

    def drain(self):
        ev, self.events = self.events, []
        return ev

    def close(self):
        self.sense.close()
