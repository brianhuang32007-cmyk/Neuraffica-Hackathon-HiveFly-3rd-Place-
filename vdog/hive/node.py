"""HiveFly node: one dog's fly brain. Explores the room, finds EXIT signs and extinguishers by
colour, walks up to each one, and reports poses and sightings to the Hive.

    PYTHONPATH=. .venv/bin/python -m vdog.hive.node --dog A --mock --camera mock --duration 60
    PYTHONPATH=. .venv/bin/python -m vdog.hive.node --dog A --port /dev/cu.usbmodemXXXX --camera webcam
    PYTHONPATH=. .venv/bin/python -m vdog.hive.node --dog A --port /dev/cu.usbmodemXXXX --camera webcam --i-have-space

Each tick (10 Hz): IMU yaw -> compass (connectome ring + gyro integrator, as fly-compass) ->
pose (odometry.py) -> camera frame -> landmarks (detect.py) -> if an unconfirmed landmark is in
view: the fly's pursuit circuit turns its bearing into a turn command and dog-follow's rules pick
a gait, until its apparent width says it is ~0.6 m away; then a confirmed sighting is posted, the
dog backs off, turns away and explores again. Otherwise: explore (walk, turn at walls/boxes from
the layout and at random intervals, seeded).

Safety (flybrain docs/adding-a-demo.md): on a real robot the legs move only with --i-have-space
(otherwise "dry": the whole brain runs, no gait is sent, the gait it would send is printed);
the robot always rests on exit (finally + first SIGINT/SIGTERM only stops the loop); a gait runs
at least --min-gait-s before the next one (stopping is immediate).
"""

from __future__ import annotations

import os

# Many small matrix-vector products per tick: BLAS worker threads only fight each other (on a
# busy laptop one 0.1 s pursuit step took 0.3-1.5 s). Must be set before numpy loads.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import importlib
import json
import math
import queue
import random
import signal
import sys
import threading
import time

from . import detect as D
from .cameras import DEFAULT_LANDMARKS, open_camera
from .odometry import HeadingEstimator, Odometry, load_gaits, wrap_deg

DEFAULT_STARTS = {"A": {"x": 1.0, "y": 1.0, "heading_deg": 90}, "B": {"x": 7.0, "y": 1.0, "heading_deg": 90}}


def load_layout(path):
    try:
        from .layout import load_layout as ll

        return ll(path)
    except Exception:  # noqa: BLE001
        if path and os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        return {"width_m": 8.0, "depth_m": 6.0, "boxes": [], "starts": DEFAULT_STARTS}


# ---------------------------------------------------------------- gait selection (dog-follow steer.py)
MIRROR = {"vtL": "vtR", "vtR": "vtL", "wkL": "wkR", "wkR": "wkL"}


class Legs:
    """Sends a gait only when it changes and the last one has run ``min_gait_s``; stopping ("up")
    is always sent at once. ``bot=None``: nothing is sent (dry / carry), ``running`` stays "up"."""

    def __init__(self, bot, min_gait_s: float, turn_sign: int = 1, send: bool = True):
        self.bot, self.min_gait_s, self.turn_sign, self.send = bot, min_gait_s, turn_sign, send
        self.current = "up"  # as chosen by the brain
        self.running = "up"  # as actually sent to the legs
        self.since = -1e9
        self.sent = 0

    def want(self, gait: str, now: float) -> bool:
        # On carpet these dogs barely rotate with the turn-in-place gait (heading moved ~0.2 deg/s
        # in the live runs), so VDOG_NO_SPIN=1 swaps it for a walking curve, which does turn.
        if os.environ.get("VDOG_NO_SPIN") == "1" and gait in ("vtL", "vtR"):
            gait = "wkL" if gait == "vtL" else "wkR"
        if gait == self.current:
            return False
        if gait != "up" and now - self.since < self.min_gait_s:
            return False
        self.current, self.since = gait, now
        if self.send and self.bot is not None:
            skill = MIRROR.get(gait, gait) if self.turn_sign < 0 else gait
            self.bot.skill(skill, wait=False)
            self.running = gait
            self.sent += 1
        return True


def make_pursuit(brain: str):
    from flybrain_models.pursuit import ProportionalSteer, PursuitCircuit

    if brain == "connectome":
        return PursuitCircuit.from_pack()  # mirror-averaged connectome, the default brain
    if brain == "rewired":
        return PursuitCircuit.from_pack(variant="rewired")
    return ProportionalSteer()


class NullMemory:
    """Memory hook interface (default no-op): on_landmark(kind, confidence) -> value,
    export_delta() -> dict | None, import_delta(d)."""

    def on_landmark(self, kind, confidence):
        return None

    def export_delta(self):
        return None

    def import_delta(self, d):
        return None


def load_memory(spec: str | None, dog: str):
    """``none`` | ``frozen`` (SharedMushroomMemory, replayed VirtualDish delta) | ``live`` |
    ``module:factory``. Any failure falls back to the no-op hook (printed)."""
    if not spec or spec == "none":
        return NullMemory()
    try:
        if spec in ("frozen", "live"):
            from .memory_hook import SharedMushroomMemory, frozen_delta_path

            kw = {}
            if spec == "frozen":
                who = "A_exit" if dog == "A" else "C_extinguisher"
                try:
                    kw["delta_file"] = frozen_delta_path(who=who)
                except Exception as e:  # noqa: BLE001
                    print(f"node: no frozen delta for {who}: {e}", flush=True)
            return SharedMushroomMemory(backend=spec, dog=dog, **kw)
        mod, _, attr = spec.partition(":")
        obj = getattr(importlib.import_module(mod), attr or "make_memory")
        try:
            return obj(dog=dog)
        except TypeError:
            return obj()
    except Exception as e:  # noqa: BLE001
        print(f"node: memory hook {spec!r} unavailable ({e}); using the no-op hook", flush=True)
        return NullMemory()


def delta_for_push(d: dict, kind: str, min_abs: float = 1e-2) -> dict | None:
    """Memory hook delta -> kwargs for HiveClient.push_synapses (only |dw| >= min_abs)."""
    if not d or "idx" not in d:
        return None
    pairs = [(int(i), float(w)) for i, w in zip(d["idx"], d["dw"]) if abs(float(w)) >= min_abs]
    meta = {k: d[k] for k in ("n_syn", "seed", "graph_seed", "pattern_seed", "label",
                              "replayed_from_simulation") if k in d}
    meta["min_abs"] = min_abs
    return dict(label=kind, idx=[p[0] for p in pairs], dw=[p[1] for p in pairs],
                wiring=d.get("wiring", "flywire"), meta=meta)


def delta_from_item(item: dict) -> dict | None:
    """A pulled /synapses item -> the dict import_delta expects (idx, dw, n_syn, label)."""
    if not isinstance(item, dict):
        return None
    if "idx" in item:
        return item
    dl, meta = item.get("delta") or {}, item.get("meta") or {}
    if "idx" not in dl:
        return None
    out = {"idx": dl["idx"], "dw": dl.get("dw", []), "label": item.get("label"),
           "wiring": item.get("wiring", "flywire"), "from": item.get("dog")}
    if "n_syn" in meta:
        out["n_syn"] = meta["n_syn"]
    return out


class MemoryWorker:
    """Runs every memory-hook call on its own thread; the control loop only enqueues.
    A call slower than ``timeout_s`` is reported (it cannot be killed, but the loop never waits)."""

    def __init__(self, memory, timeout_s: float = 2.0):
        self.memory, self.timeout_s = memory, timeout_s
        self.q: queue.Queue = queue.Queue(maxsize=50)
        self.results: queue.Queue = queue.Queue()  # (kind, delta) to push
        self.busy_since = None
        self.n = {"events": 0, "exports": 0, "imports": 0, "errors": 0, "slow": 0}
        self.last_value = {}
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def submit(self, fn, *args) -> bool:
        if self.busy_since is not None and time.monotonic() - self.busy_since > self.timeout_s:
            self.n["slow"] += 1
            return False  # hook is stuck: drop instead of piling up
        try:
            self.q.put_nowait((fn, args))
            return True
        except queue.Full:
            return False

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            fn, args = item
            self.busy_since = time.monotonic()
            try:
                if fn == "landmark":
                    kind, conf, export = args
                    self.last_value[kind] = self.memory.on_landmark(kind, conf)
                    self.n["events"] += 1
                    if export:
                        d = self.memory.export_delta()
                        p = delta_for_push(d, kind) if isinstance(d, dict) else None
                        if p and p["idx"]:
                            self.results.put(p)
                            self.n["exports"] += 1
                elif fn == "import":
                    for it in args[0]:
                        d = delta_from_item(it)
                        if d is not None and self.memory.import_delta(d):
                            self.n["imports"] += 1
            except Exception as e:  # noqa: BLE001
                self.n["errors"] += 1
                print(f"node: memory hook error: {e}", flush=True)
            finally:
                if time.monotonic() - self.busy_since > self.timeout_s:
                    self.n["slow"] += 1
                self.busy_since = None

    def close(self):
        try:
            self.q.put_nowait(None)
        except queue.Full:
            pass
        self.th.join(0.5)


# ---------------------------------------------------------------- hive posting off the control loop
class _FallbackClient:
    def __init__(self, url, dog):
        import requests

        self.url, self.dog, self.s = url.rstrip("/"), dog, requests.Session()
        self.ok = True

    def _post(self, path, body):
        try:
            r = self.s.post(self.url + path, json={"dog": self.dog, "t": time.time(), **body}, timeout=0.3)
            self.ok = True
            return r.json()
        except Exception:  # noqa: BLE001
            self.ok = False
            return None

    def pose(self, **kw):
        return self._post("/pose", kw)

    def sighting(self, **kw):
        return self._post("/sighting", kw)

    def push_synapses(self, **kw):
        idx, dw = kw.pop("idx", []), kw.pop("dw", [])
        return self._post("/synapses", {**kw, "delta": {"idx": idx, "dw": dw}})

    def pull_synapses(self):
        return []


def make_client(url, dog):
    if not url or url == "none":
        return None
    try:
        from .client import HiveClient

        return HiveClient(url, dog)
    except Exception:  # noqa: BLE001
        return _FallbackClient(url, dog)


class Poster:
    """Hive calls on a worker thread so a slow Hive never stalls the 10 Hz loop.
    Poses: latest only (one slot, overwritten). Sightings and synapse pushes: own queues, never
    dropped, retried until the Hive answers. Pulls: at most one pending."""

    def __init__(self, client):
        self.client = client
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.pose_slot = None
        self.sightings: list = []
        self.pushes: list = []
        self.pull_wanted = False
        self.pulled: queue.Queue = queue.Queue()
        self.n = {"pose": 0, "sighting": 0, "push": 0, "pull": 0, "dropped": 0, "retries": 0}
        self._stop = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def call(self, name, kwargs=None):
        if self.client is None:
            return
        with self.lock:
            if name == "pose":
                if self.pose_slot is not None:
                    self.n["superseded"] = self.n.get("superseded", 0) + 1  # older pose replaced: fine
                self.pose_slot = kwargs or {}
            elif name == "sighting":
                self.sightings.append(kwargs or {})
            elif name == "push_synapses":
                self.pushes.append(kwargs or {})
            elif name == "pull":
                self.pull_wanted = True
        self.wake.set()

    @property
    def pending(self) -> int:
        with self.lock:
            return len(self.sightings) + len(self.pushes)

    def _ok(self, res) -> bool:
        return res is not None or getattr(self.client, "ok", True) is not False

    def _run(self):
        while not self._stop.is_set():
            self.wake.wait(0.5)
            self.wake.clear()
            while True:
                with self.lock:
                    if self.sightings:
                        name, kw = "sighting", self.sightings[0]
                    elif self.pushes:
                        name, kw = "push_synapses", self.pushes[0]
                    elif self.pose_slot is not None:
                        name, kw, self.pose_slot = "pose", self.pose_slot, None
                    elif self.pull_wanted:
                        name, kw, self.pull_wanted = "pull", None, False
                    else:
                        break
                try:
                    if name == "pull":
                        got = self.client.pull_synapses() or []
                        for it in got if isinstance(got, list) else [got]:
                            self.pulled.put(it)
                        ok = True
                    else:
                        ok = self._ok(getattr(self.client, name)(**kw))
                except Exception as e:  # noqa: BLE001
                    print(f"node: hive {name} failed: {e}", flush=True)
                    ok = False
                key = {"push_synapses": "push"}.get(name, name)
                if ok:
                    self.n[key] += 1
                    with self.lock:
                        if name == "sighting" and self.sightings and self.sightings[0] is kw:
                            self.sightings.pop(0)
                        elif name == "push_synapses" and self.pushes and self.pushes[0] is kw:
                            self.pushes.pop(0)
                else:
                    self.n["retries"] += 1
                    if self._stop.wait(0.5):  # Hive down: back off, keep the item
                        return
                    break

    def close(self, timeout=1.5):
        # give queued sightings a last chance, then stop
        end = time.monotonic() + timeout
        while self.pending and time.monotonic() < end:
            self.wake.set()
            time.sleep(0.05)
        self._stop.set()
        self.wake.set()
        self.th.join(0.5)

# ---------------------------------------------------------------- the simulated body (--mock)
class SimBody:
    """The TRUE pose in the simulator: moves by the gait that is running, with a per-seed speed
    error (so odometry is not trivially perfect); cannot pass walls or boxes."""

    def __init__(self, x, y, h, gaits, layout, seed=0):
        self.x, self.y, self.h = x, y, h
        self.gaits = gaits
        self.layout = layout
        rng = random.Random(seed + 101)
        self.vscale = 1.0 + rng.uniform(-0.08, 0.08)
        self.wscale = 1.0 + rng.uniform(-0.08, 0.08)
        self.lock = threading.Lock()

    def blocked(self, x, y):
        W, Dp = self.layout.get("width_m", 8.0), self.layout.get("depth_m", 6.0)
        if not (0.08 <= x <= W - 0.08 and 0.08 <= y <= Dp - 0.08):
            return True
        for b in self.layout.get("boxes", []):
            if b["x"] - 0.08 <= x <= b["x"] + b["w"] + 0.08 and b["y"] - 0.08 <= y <= b["y"] + b["h"] + 0.08:
                return True
        return False

    def step(self, gait, dt):
        v, w = self.gaits.get(gait, (0.0, 0.0))
        with self.lock:
            self.h = wrap_deg(self.h + w * self.wscale * dt)
            nx = self.x + v * self.vscale * dt * math.cos(math.radians(self.h))
            ny = self.y + v * self.vscale * dt * math.sin(math.radians(self.h))
            if not self.blocked(nx, ny):
                self.x, self.y = nx, ny

    def pose(self):
        with self.lock:
            return self.x, self.y, self.h


# ---------------------------------------------------------------- the brain
class Brain:
    def __init__(self, a, layout, rng):
        self.a, self.layout, self.rng = a, layout, rng
        self.pursuit = make_pursuit(a.brain)
        self.state = "explore"
        self.state_t = 0.0
        self.turn_target = None
        self.next_wander = a.explore_s
        self.target = None  # {"kind", "bearing", "range", "last", "n", "pos": [...]}
        self.confirmed: list[dict] = []  # {"kind","x","y"}
        self.first_posted: dict[str, float] = {}
        self.turn = None

    def known(self, kind, x, y, r=1.0):
        return any(c["kind"] == kind and math.hypot(c["x"] - x, c["y"] - y) < r for c in self.confirmed)

    def _set(self, state, now):
        self.state, self.state_t = state, now

    def _start_turn(self, now, delta_deg, heading):
        self.turn_target = wrap_deg(heading + delta_deg)
        self._set("turn", now)

    def _wall_ahead(self, x, y, h, dists=None, margin=None):
        W, Dp = self.layout.get("width_m", 8.0), self.layout.get("depth_m", 6.0)
        m = self.a.wall_margin if margin is None else margin
        for d in dists or (0.3, self.a.look_ahead):
            px, py = x + d * math.cos(math.radians(h)), y + d * math.sin(math.radians(h))
            if not (m <= px <= W - m and m <= py <= Dp - m):
                return True
            for b in self.layout.get("boxes", []):
                if b["x"] - 0.15 <= px <= b["x"] + b["w"] + 0.15 and b["y"] - 0.15 <= py <= b["y"] + b["h"] + 0.15:
                    return True
        return False

    def _turn_toward_centre(self, x, y, h):
        cx, cy = self.layout.get("width_m", 8.0) / 2, self.layout.get("depth_m", 6.0) / 2
        to_c = math.degrees(math.atan2(cy - y, cx - x))
        side = 1 if wrap_deg(to_c - h) >= 0 else -1
        return side * self.rng.uniform(70, 130)

    def step(self, now, dt, pose, dets, events) -> str:
        a = self.a
        x, y, h = pose
        self.turn = None
        # landmarks in view that are not yet confirmed
        fresh = []
        for d in dets:
            if d["confidence"] < a.min_conf:
                continue
            ang = math.radians(h + d["bearing_deg"])
            lx, ly = x + d["range_m"] * math.cos(ang), y + d["range_m"] * math.sin(ang)
            # landmarks hang on walls or inside the room: clamp to the room
            lx = min(max(lx, 0.0), self.layout.get("width_m", 8.0))
            ly = min(max(ly, 0.0), self.layout.get("depth_m", 6.0))
            d = dict(d, x=lx, y=ly)
            if self.known(d["kind"], lx, ly):
                continue
            fresh.append(d)
            postable = not d["clipped"] and d["range_m"] <= a.max_range_m
            if postable and now - self.first_posted.get(d["kind"], -1e9) > a.first_every_s:
                self.first_posted[d["kind"]] = now
                events.append(("sighting", dict(kind=d["kind"], x=lx, y=ly, bearing_deg=d["bearing_deg"],
                                                range_m=d["range_m"], confidence=round(0.35 * d["confidence"], 3)),
                               False))

        if self.state in ("explore", "turn", "search") and fresh:
            best = max(fresh, key=lambda d: d["confidence"])
            self.target = {"kind": best["kind"], "bearing": best["bearing_deg"], "range": best["range_m"],
                           "last": now, "n": 0, "pos": []}
            self.pursuit.reset()
            self._set("approach", now)

        if self.state == "approach":
            t = self.target
            match = [d for d in fresh if d["kind"] == t["kind"]]
            if match:
                d = min(match, key=lambda d: abs(d["bearing_deg"] - t["bearing"]))
                k = min(1.0, dt / a.smooth_s)
                t["bearing"] += k * (d["bearing_deg"] - t["bearing"])
                t["range"] += min(1.0, 2 * k) * (d["range_m"] - t["range"])
                t["last"], t["n"] = now, t["n"] + 1
                if d["range_m"] < 1.5 and not d["clipped"]:
                    t["pos"].append((d["x"], d["y"], d["confidence"]))
                    t["pos"] = t["pos"][-6:]
            if now - t["last"] > a.lost_s:
                self._set("search", now)
                return "vtL" if t["bearing"] > 0 else "vtR"
            if now - self.state_t > a.approach_timeout_s:  # never chase one target forever
                print(f"node: approach timed out after {a.approach_timeout_s:.0f} s", flush=True)
                self._set("search", now)
                return "vtL" if t["bearing"] > 0 else "vtR"
            if t["range"] <= a.approach_m and t["n"] >= 3 and t["pos"]:
                px = sum(p[0] for p in t["pos"]) / len(t["pos"])
                py = sum(p[1] for p in t["pos"]) / len(t["pos"])
                conf = min(0.95, 0.6 + 0.4 * max(p[2] for p in t["pos"]))
                self.confirmed.append({"kind": t["kind"], "x": px, "y": py})
                events.append(("sighting", dict(kind=t["kind"], x=px, y=py, bearing_deg=round(t["bearing"], 2),
                                                range_m=round(t["range"], 3), confidence=round(conf, 3)), True))
                self._set("backoff", now)
                return "bkF"
            if self._wall_ahead(x, y, h, dists=(0.25,), margin=0.15):  # landmark-on-wall safe stop
                print("node: wall/box ahead during approach: backing off", flush=True)
                self._set("backoff", now)
                return "bkF"
            # Fly eye: the picture drives the LC10a visual neurons directly (vdog/hive/flyeye.py);
            # falls back to the kit's bearing input when there is no image profile or a baseline brain.
            from . import flyeye as _fe
            _prof = (getattr(self, "retina", None) or {}).get(t["kind"])
            if _prof is not None and _fe.is_fly_circuit(self.pursuit) and float(_prof[1].max()) > 0:
                self.turn = math.degrees(_fe.step_retina(self.pursuit, _prof, dt).turn)
                self.vision_mode = "image->LC10a"
            else:
                self.turn = math.degrees(self.pursuit.step(math.radians(t["bearing"]), dt).turn)
                self.vision_mode = "bearing"
            if abs(self.turn) >= a.spin_turn:
                return "vtL" if self.turn > 0 else "vtR"
            if abs(self.turn) >= a.curve_turn:
                return "wkL" if self.turn > 0 else "wkR"
            return "crF" if t["range"] < a.slow_m else "wkF"

        if self.state == "search":
            if now - self.state_t > a.search_s:
                self._set("explore", now)
            else:
                return "vtL" if self.target and self.target["bearing"] > 0 else "vtR"

        if self.state == "backoff":
            if now - self.state_t < a.backoff_s:
                return "bkF"
            side = self.rng.choice((-1, 1))
            self._start_turn(now, side * self.rng.uniform(110, 160), h)

        if self.state == "turn":
            err = wrap_deg(self.turn_target - h)
            if abs(err) < a.turn_tol or now - self.state_t > a.turn_timeout_s:
                self._set("explore", now)
                self.next_wander = now + a.explore_s * self.rng.uniform(0.7, 1.3)
            else:
                return "vtL" if err > 0 else "vtR"

        # explore
        if self._wall_ahead(x, y, h):
            self._start_turn(now, self._turn_toward_centre(x, y, h), h)
            return "vtL" if wrap_deg(self.turn_target - h) > 0 else "vtR"
        if a.explore_s > 0 and now >= self.next_wander:
            self._start_turn(now, self.rng.choice((-1, 1)) * self.rng.uniform(30, 90), h)
            return "vtL" if wrap_deg(self.turn_target - h) > 0 else "vtR"
        return "wkF"


# ---------------------------------------------------------------- swarm roles (scout / follower)
class FrameSender:
    """Scout: posts its latest camera picture (JPEG) to the Hive about every ``period_s``, on its
    own thread; the control loop only hands over the newest frame (one slot, overwritten)."""

    def __init__(self, client, period_s: float = 1.0, quality: int = 70):
        self.client, self.period_s, self.quality = client, period_s, quality
        self.slot = None
        self.lock = threading.Lock()
        self.n = 0
        self._stop = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def offer(self, frame):
        if frame is not None:
            with self.lock:
                self.slot = frame

    def _run(self):
        import cv2

        while not self._stop.wait(self.period_s):
            with self.lock:
                f, self.slot = self.slot, None
            if f is None or not hasattr(self.client, "post_frame"):
                continue
            try:
                ok, buf = cv2.imencode(".jpg", f, [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
                if ok and self.client.post_frame(buf.tobytes()) is not None:
                    self.n += 1
            except Exception as e:  # noqa: BLE001
                print(f"node: frame post failed: {e}", flush=True)

    def close(self):
        self._stop.set()
        self.th.join(0.5)


class Follower:
    """Follower (no camera): every ~``assign_s`` asks the Hive for a target (/assign), takes the next
    waypoint on the A* path, and feeds the bearing from its own pose to that waypoint into the fly
    PursuitCircuit, with the same gait rules as an approach to a seen landmark. Within ``reach_m``
    of a landmark target it stops, reports /visit and asks for the next one. Hive calls run on a
    worker thread; the control loop never waits on the network."""

    def __init__(self, a, brain, client, reach_m: float = 0.6, assign_s: float = 1.0, wp_m: float = 0.35):
        self.a, self.brain, self.client = a, brain, client
        self.reach_m, self.assign_s, self.wp_m = reach_m, assign_s, wp_m
        self.lock = threading.Lock()
        self.task = None          # latest /assign answer
        self.state = "wait"       # wait | go | stop
        self.state_t = 0.0
        self.turn = None
        self.just_reached = None  # landmark dict, consumed by the loop
        self.visited: set = set()
        self.wake = threading.Event()
        self.visits: queue.Queue = queue.Queue()
        self.n = {"assign": 0, "visit": 0}
        self._stop = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        while not self._stop.is_set():
            while not self.visits.empty():
                lid = self.visits.get_nowait()
                try:
                    if self.client.visit(lid) is None:  # Hive down: retry later
                        self.visits.put(lid)
                        break
                    self.n["visit"] += 1
                except Exception as e:  # noqa: BLE001
                    print(f"node: visit failed: {e}", flush=True)
            try:
                gk = getattr(self, "goal_kind", None)
                t = (self.client.assign(gk) if gk else self.client.assign()) if hasattr(self.client, "assign") else None
            except Exception:  # noqa: BLE001
                t = None
            if isinstance(t, dict):
                lm = t.get("landmark") or {}
                if lm.get("id") in self.visited:  # Hive has not seen our visit yet
                    t = None
                else:
                    self.n["assign"] += 1
                    with self.lock:
                        self.task = t
            self.wake.wait(self.assign_s)
            self.wake.clear()

    def step(self, now, dt, pose) -> str:
        a, x, y, h = self.a, *pose
        self.turn = None
        with self.lock:
            t = self.task
        if self.state == "stop" and now - self.state_t < 1.5:
            return "up"
        if not t or t.get("kind") not in ("landmark", "explore") or not t.get("goal"):
            self.state = "wait"
            return "up"
        if self.state != "go":
            self.state, self.state_t = "go", now
            self.brain.pursuit.reset()
        gx, gy = t["goal"]
        dist = math.hypot(gx - x, gy - y)
        lm = t.get("landmark")
        if t["kind"] == "landmark" and lm and dist <= self.reach_m:
            self.visited.add(lm["id"])
            self.visits.put(lm["id"])
            with self.lock:
                self.task = None
            self.just_reached = lm
            self.state, self.state_t = "stop", now
            self.wake.set()
            return "up"
        if t["kind"] == "explore" and dist <= self.reach_m:
            with self.lock:
                self.task = None
            self.wake.set()
            self.state, self.state_t = "wait", now
            return "up"
        # next waypoint: the first path point (after the start) farther than wp_m from us
        wx, wy = gx, gy
        for px, py in (t.get("path") or [])[1:]:
            if math.hypot(px - x, py - y) > self.wp_m:
                wx, wy = px, py
                break
        bearing = wrap_deg(math.degrees(math.atan2(wy - y, wx - x)) - h)
        if abs(bearing) > 70:  # target outside the fly circuit's visual field: turn in place to face it
            self.turn = None
            return "vtL" if bearing >= 0 else "vtR"
        if self.brain._wall_ahead(x, y, h, dists=(0.25,), margin=0.15) and abs(bearing) < 60:
            return "vtL" if bearing >= 0 else "vtR"  # safe: turn in place, never walk into a wall
        self.turn = math.degrees(self.brain.pursuit.step(math.radians(bearing), dt).turn)
        if abs(self.turn) >= a.spin_turn:
            return "vtL" if self.turn > 0 else "vtR"
        if abs(self.turn) >= a.curve_turn:
            return "wkL" if self.turn > 0 else "wkR"
        return "crF" if dist < a.slow_m else "wkF"

    def close(self):
        self._stop.set()
        self.wake.set()
        self.th.join(0.5)


# ---------------------------------------------------------------- CLI
def build_parser():
    p = argparse.ArgumentParser(prog="vdog.hive.node", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    link = p.add_mutually_exclusive_group(required=True)
    link.add_argument("--mock", action="store_true", help="simulated robot (flybrain MockBittle) + simulated body")
    link.add_argument("--port", metavar="PATH", help="the dog's USB serial port")
    link.add_argument("--ble", nargs="?", const="", default=None, metavar="NAME", help="Bluetooth name")
    p.add_argument("--dog", default="A")
    p.add_argument("--goal", default="", help="goal run: explore until the Hive knows a landmark of this kind "
                   "(e.g. exit), then every dog walks to it and the mission ends")
    p.add_argument("--role", choices=("scout", "follower"), default="scout",
                   help="scout: explores with its camera (posts its picture to the Hive ~1 Hz); "
                        "follower: no camera needed, walks to what the Hive assigns (/assign)")
    p.add_argument("--frame-s", type=float, default=1.0, help="scout: post the camera picture this often (0: never)")
    p.add_argument("--camera", default="mock",
                   help="mock | webcam[:N] | http://IP:81/stream | http://IP/capture | serial:/dev/cu.usbmodemXXX | none")
    p.add_argument("--hive", default="http://127.0.0.1:8800", help="Hive URL, or none")
    p.add_argument("--i-have-space", action="store_true", help="let the real robot walk")
    p.add_argument("--duration", type=float, default=0, help="stop after S seconds (0: never)")
    p.add_argument("--carry", action="store_true", help="carried by hand: no gait commands; type metres + Enter to step")
    p.add_argument("--brain", choices=("connectome", "rewired", "baseline"), default="connectome")
    p.add_argument("--rate", type=float, default=10.0)
    p.add_argument("--pose-heading", choices=("ring", "gyro"), default="ring",
                   help="heading used for the pose: the fly compass ring (driven by --brain) or the gyro "
                        "integrator (the ring has an angle-dependent bias of up to ~25 deg)")
    p.add_argument("--layout", default="room/layout.json")
    p.add_argument("--allow-default-layout", action="store_true",
                   help="let a real robot walk without a measured room/layout.json (phantom boxes!)")
    p.add_argument("--gaits", default="room/gaits.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--memory", default="frozen",
                   help="frozen (SharedMushroomMemory, replayed VirtualDish delta) | live | none | module:factory")
    p.add_argument("--memory-timeout-s", type=float, default=2.0)
    p.add_argument("--sync-s", type=float, default=3.0, help="push/pull synapses this often")
    p.add_argument("--pose-hz", type=float, default=5.0)
    p.add_argument("--trace-dir", default="results/hive")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--obstacle-url", default=None, help="depth service, e.g. http://127.0.0.1:8870 (GET /obstacle); none: off")
    p.add_argument("--avoider", choices=("fly", "threshold", "rewired"), default="fly",
                   help="obstacle decision: fly escape circuit, rewired control, or plain 0.45 m threshold")
    r = p.add_argument_group("robot")
    r.add_argument("--yaw-sign", type=int, choices=(1, -1), default=1, help="-1 if the IMU yaw grows clockwise")
    r.add_argument("--turn-sign", type=int, choices=(1, -1), default=1, help="-1 if vtL/wkL turn the robot right")
    r.add_argument("--drift-cal-s", type=float, default=3.0, help="real robot: measure yaw drift standing still (0: skip)")
    r.add_argument("--imu-hz", type=float, default=20.0)
    r.add_argument("--stand", action="store_true", help="dry mode on a real robot: still stand up and centre the head")
    r.add_argument("--frame-max-age-s", type=float, default=0.5, help="ignore camera frames older than this")
    s = p.add_argument_group("behaviour")
    s.add_argument("--explore-s", type=float, default=12.0, help="random turn about this often while exploring (0: only at walls)")
    s.add_argument("--approach-m", type=float, default=0.6, help="confirm a landmark at this range")
    s.add_argument("--slow-m", type=float, default=0.9, help="crawl inside this range")
    s.add_argument("--min-conf", type=float, default=0.35)
    s.add_argument("--first-every-s", type=float, default=3.0, help="unconfirmed sightings at most this often per kind")
    s.add_argument("--smooth-s", type=float, default=0.4)
    s.add_argument("--spin-turn", type=float, default=95.0, help="deg/s pursuit turn: turn in place above this")
    s.add_argument("--curve-turn", type=float, default=40.0, help="deg/s pursuit turn: walk a curve above this")
    s.add_argument("--min-gait-s", type=float, default=1.2)
    s.add_argument("--lost-s", type=float, default=1.0)
    s.add_argument("--search-s", type=float, default=3.0)
    s.add_argument("--backoff-s", type=float, default=1.5)
    s.add_argument("--turn-tol", type=float, default=12.0)
    s.add_argument("--turn-timeout-s", type=float, default=8.0)
    s.add_argument("--wall-margin", type=float, default=0.35)
    s.add_argument("--look-ahead", type=float, default=0.6)
    s.add_argument("--approach-timeout-s", type=float, default=20.0, help="give up one approach after this long")
    s.add_argument("--max-range-m", type=float, default=2.5,
                   help="unconfirmed sightings are posted only nearer than this (and not clipped at the frame edge)")
    D.add_args(p)
    return p


def main(argv=None, client=None, result: dict | None = None) -> int:
    a = build_parser().parse_args(argv)
    stop = threading.Event()
    old = {}

    def on_signal(*_):
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        stop.set()

    if (a.port is not None or a.ble is not None) and a.i_have_space and not a.carry \
            and not os.path.exists(a.layout) and not a.allow_default_layout:
        print(f"node: refusing to walk: {a.layout} is missing, so walls and boxes would be the default "
              "8 x 6 m room with phantom furniture. Write the measured layout first, or pass "
              "--allow-default-layout (with a spotter).", file=sys.stderr, flush=True)
        return 2

    if threading.current_thread() is threading.main_thread():
        for sg in (signal.SIGINT, signal.SIGTERM):
            old[sg] = signal.getsignal(sg)
            signal.signal(sg, on_signal)

    real = a.port is not None or a.ble is not None
    send = (a.mock or (real and a.i_have_space)) and not a.carry
    mode = "carry" if a.carry else ("walk" if send else "dry")
    if real and not a.i_have_space and not a.carry:
        print("node: DRY mode: brain runs, no gait is sent; add --i-have-space to let the robot walk", flush=True)

    layout = load_layout(a.layout)
    gaits = load_gaits(a.gaits)
    st = layout.get("starts", DEFAULT_STARTS).get(a.dog) or DEFAULT_STARTS.get(a.dog, DEFAULT_STARTS["A"])
    x0, y0, h0 = float(st["x"]), float(st["y"]), float(st.get("heading_deg", 90))
    rng = random.Random(a.seed * 31 + ord(a.dog[0]))
    cfg = D.config_from_args(a)

    sim = SimBody(x0, y0, h0, gaits, layout, seed=a.seed) if a.mock else None
    landmarks = layout.get("landmarks") or DEFAULT_LANDMARKS

    from flybrain_edge.bittle import Bittle, MockBittle, MockTransport, TransportError, open_transport
    from flybrain_edge.bittle.robot import BittleError

    mock_robot = None
    if a.mock:
        mock_robot = MockBittle(seed=a.seed)
        boot = mock_robot.world_yaw
        mock_robot.trajectory = lambda t: boot + wrap_deg(sim.pose()[2] - h0)
        bot = Bittle(MockTransport(mock_robot), yaw_sign=a.yaw_sign)
    else:
        bot = Bittle(open_transport(port=a.port, ble=a.ble), yaw_sign=a.yaw_sign)
    if result is not None:
        result.update(bot=bot, mock_robot=mock_robot, sim=sim)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    os.makedirs(a.trace_dir, exist_ok=True)
    trace_path = os.path.join(a.trace_dir, f"node_{a.dog}_{stamp}.jsonl")
    trace = open(trace_path, "w")
    poster = Poster(client if client is not None else make_client(a.hive, a.dog))
    memory = load_memory(a.memory, a.dog)
    memw = MemoryWorker(memory, a.memory_timeout_s)
    exported_kinds: set = set()
    cam = None
    follower = framer = None
    goal_next, goal_done_t, goal_box, goal_poll = 0.0, None, {"lm": None}, threading.Event()
    code = 0
    stats = {"ticks": 0, "sightings": 0, "confirmed": 0, "poses": 0}
    try:
        print(f"node {a.dog}: connecting ({'mock' if a.mock else a.port or 'ble'}) ...", flush=True)
        try:
            bot.connect(boot_timeout=0.5 if a.mock else 12.0)
        except (TransportError, BittleError, OSError) as e:
            print(f"node: cannot connect to the robot: {e}", file=sys.stderr, flush=True)
            return (code := 4)
        if not a.carry and (send or a.stand):
            bot.skill("up", timeout=5.0)
            bot.set_joint(0, 0)  # head straight: the camera looks where the body points
        elif not a.carry:
            print("node: dry run: the robot stays lying down (add --stand to stand it up)", flush=True)
        bot.poll_imu(a.imu_hz)
        if real and a.drift_cal_s > 0:
            print(f"node: measuring yaw drift for {a.drift_cal_s:.0f} s: keep the robot still", flush=True)
            print(f"node: yaw drift {bot.measure_yaw_drift(a.drift_cal_s):+.2f} deg/s", flush=True)

        heading = HeadingEstimator(h0, a.brain, seed=a.seed)
        odo = Odometry(x0, y0, h0, gaits, layout.get("width_m", 8.0), layout.get("depth_m", 6.0))
        cam = open_camera(a.camera, pose=sim.pose if sim else None, landmarks=landmarks, fov_deg=a.fov,
                          seed=a.seed, rotate=a.rotate, mirror=a.mirror)
        legs = Legs(bot, a.min_gait_s, a.turn_sign, send=send)
        avoid = None
        if a.obstacle_url and a.obstacle_url != "none":
            from .obstacle import AvoidHook
            avoid = AvoidHook(a.obstacle_url, a.avoider)
            print(f"node {a.dog}: obstacle avoidance on ({a.avoider}) from {a.obstacle_url}", flush=True)
        brain = Brain(a, layout, rng)
        if a.goal and poster.client is not None:
            def _goal_watch():
                while True:
                    goal_poll.wait()
                    goal_poll.clear()
                    try:
                        st = poster.client.state() or {}
                        for _lm in st.get("landmarks", []):
                            if _lm.get("kind") == a.goal and _lm.get("confidence", 0) >= 0.2:
                                goal_box["lm"] = _lm
                                return
                    except Exception:  # noqa: BLE001
                        pass
            threading.Thread(target=_goal_watch, daemon=True).start()
            print(f"node {a.dog}: GOAL RUN: explore until a {a.goal.upper()} is on the shared map, then go to it", flush=True)
        if a.role == "follower":
            if poster.client is None:
                print("node: --role follower needs a Hive (--hive URL)", file=sys.stderr, flush=True)
                return (code := 2)
            follower = Follower(a, brain, poster.client)
            print(f"node {a.dog}: FOLLOWER: walks to targets the Hive assigns (what the scout saw)", flush=True)
        elif a.frame_s > 0 and poster.client is not None and a.camera != "none":
            framer = FrameSender(poster.client, a.frame_s)
        if result is not None:
            result.update(brain=brain, legs=legs, odo=odo, trace=trace_path)

        steps_in: queue.Queue = queue.Queue()
        if a.carry and not a.mock:
            def read_steps():
                for line in sys.stdin:
                    try:
                        steps_in.put(float(line.strip() or "0.25"))
                    except ValueError:
                        pass
            threading.Thread(target=read_steps, daemon=True).start()
            print("node: carry mode: type metres moved along the heading + Enter (empty = 0.25)", flush=True)

        print(f"node {a.dog}: running, brain={a.brain}, mode={mode}, camera={a.camera}, trace {trace_path}", flush=True)
        period = 1.0 / a.rate
        t0 = last = time.monotonic()
        next_pose = next_sync = next_print = next_camerr = 0.0
        while not stop.wait(max(0.0, period - (time.monotonic() - last))):
            now = time.monotonic()
            dt_raw, last = now - last, now
            dt = min(dt_raw, 0.3)  # models only: a stall must not blow them up (odometry keeps dt_raw)
            tr = now - t0
            if goal_done_t is not None and tr > goal_done_t + 2.0:
                break
            if a.duration and tr > a.duration:
                break
            # 1. body (simulator only) moves by what is running
            if sim is not None:
                sim.step(legs.current if a.carry else legs.running, dt_raw)
            # 2. IMU -> compass
            h = heading.update(bot.latest_sample, dt)
            if a.pose_heading == "gyro":
                h = heading.heading_gyro_deg
            # 3. odometry: the gait that is actually moving the dog
            moving = legs.running if send else (legs.current if (a.carry and a.mock) else "up")
            odo.step(moving, dt_raw, h)
            while not steps_in.empty():
                odo.nudge(steps_in.get())
            pose = (odo.x, odo.y, odo.heading_deg)
            # 4. camera -> landmarks
            frame, ft = cam.read() if cam else (None, 0.0)
            if framer is not None:
                framer.offer(frame)
            if frame is not None and time.monotonic() - ft > a.frame_max_age_s:
                frame = None  # a frozen stream must not keep showing the same landmark
                stats["stale"] = stats.get("stale", 0) + 1
            if now >= next_camerr:
                next_camerr = now + 2.0
                err = getattr(cam, "error", None)
                if err:
                    print(f"{tr:6.1f}s  CAMERA: {err}", flush=True)
            dets = D.detect(frame, cfg) if frame is not None else []
            try:
                from . import flyeye as _fe
                brain.retina = _fe.retina_profiles(frame, cfg, fov_deg=getattr(a, "fov", 60.0)) if frame is not None else {}
            except Exception as _e:  # never let the eye front end stop the loop
                brain.retina = {}
            # 5. brain
            events: list = []
            # Goal run: once ANY dog has put the goal on the shared map, this dog stops exploring
            # and walks to it through the Hive's route, steered by its own fly pursuit circuit.
            if a.goal and follower is None and poster.client is not None and tr >= goal_next:
                goal_next = tr + 1.0
                goal_poll.set()
            if a.goal and follower is None and goal_box.get("lm") is not None:
                glm = goal_box["lm"]
                who = ",".join(glm.get("dogs", [])) or "?"
                print(f"{tr:6.1f}s  GOAL FOUND: {a.goal.upper()} on the shared map (seen by {who}) at "
                      f"{glm['x']:.2f},{glm['y']:.2f}: dog {a.dog} heads for it", flush=True)
                follower = Follower(a, brain, poster.client)
                follower.goal_kind = a.goal
            if follower is not None:
                gait = follower.step(tr, dt, pose)
                if follower.just_reached:
                    lm, follower.just_reached = follower.just_reached, None
                    seen = ",".join(d for d in lm.get("dogs", []) if d != a.dog) or "?"
                    print(f"{tr:6.1f}s  follower {a.dog} reached {str(lm.get('kind', '')).upper()} seen by {seen} "
                          f"({lm['id']} at {lm['x']:.2f},{lm['y']:.2f}; pose {odo.x:.2f},{odo.y:.2f})", flush=True)
                    stats["visits"] = stats.get("visits", 0) + 1
                    rv = {"id": lm["id"], "kind": lm.get("kind"), "x": lm["x"], "y": lm["y"],
                          "pose": [round(odo.x, 3), round(odo.y, 3)]}
                    if sim is not None:
                        rv["true"] = [round(v, 3) for v in sim.pose()[:2]]
                    stats.setdefault("reached", []).append(rv)
                    next_sync = 0.0  # pull and import the other dogs' deltas now
                    if a.goal and lm.get("kind") == a.goal:
                        print(f"{tr:6.1f}s  MISSION COMPLETE: dog {a.dog} is at the {a.goal.upper()}", flush=True)
                        stats["mission_complete_s"] = round(tr, 1)
                        goal_done_t = tr
            else:
                gait = brain.step(tr, dt, pose, dets, events)
            _near_goal = False  # the goal object itself must not set off the reflex on the final approach
            if follower is not None:
                _t = follower.task
                if _t and _t.get("kind") == "landmark" and _t.get("goal"):
                    _near_goal = math.hypot(_t["goal"][0] - pose[0], _t["goal"][1] - pose[1]) < 1.0
            if avoid is not None and not _near_goal:  # obstacle avoidance overrides the behaviour for ~2.5 s
                gait = avoid.tick(tr, dt, gait, legs)
            try:
                changed = legs.want(gait, tr)
            except Exception as e:  # noqa: BLE001 - lost link: stop on purpose; finally rests
                print(f"node: robot link error ({e}); stopping", file=sys.stderr, flush=True)
                code = 4
                break
            for kind, body, confirmed in events:
                body = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in body.items()}
                poster.call("sighting", body)
                stats["sightings"] += 1
                stats["confirmed"] += int(confirmed)
                export = confirmed and body["kind"] not in exported_kinds
                if export:
                    exported_kinds.add(body["kind"])
                if confirmed:
                    memw.submit("landmark", body["kind"], body["confidence"], export)
                tag = "CONFIRMED" if confirmed else "seen"
                print(f"{tr:6.1f}s  {tag} {body['kind']} at ({body['x']:.2f}, {body['y']:.2f}) "
                      f"range {body['range_m']:.2f} m conf {body['confidence']:.2f}", flush=True)
            if not send and changed and not a.quiet:
                print(f"{tr:6.1f}s  would send {gait}  ({brain.state})", flush=True)
            # 6. hive
            if now >= next_pose:
                next_pose = now + 1.0 / a.pose_hz
                poster.call("pose", dict(x=round(odo.x, 3), y=round(odo.y, 3), heading_deg=round(h, 2),
                                         heading_gyro_deg=round(heading.heading_gyro_deg, 2), gait=legs.current,
                                         role=a.role))
                stats["poses"] += 1
            if a.sync_s > 0 and now >= next_sync:
                next_sync = now + a.sync_s
                while not memw.results.empty():  # deltas the memory worker exported
                    poster.call("push_synapses", memw.results.get_nowait())
                poster.call("pull")
                items = []
                while not poster.pulled.empty():
                    items.append(poster.pulled.get_nowait())
                if items:
                    memw.submit("import", items)
            rec = {"t": round(tr, 3), "state": follower.state if follower else brain.state, "gait": legs.current, "sent": legs.running,
                   "x": round(odo.x, 3), "y": round(odo.y, 3), "h": round(h, 2),
                   "h_ring": round(heading.heading_deg, 2), "h_gyro": round(heading.heading_gyro_deg, 2), "h_imu": round(heading.heading_imu_deg, 2),
                   "turn": None if brain.turn is None else round(brain.turn, 1),
                   "dets": [{k: dd[k] for k in ("kind", "bearing_deg", "range_m", "confidence")} for dd in dets]}
            if sim is not None:
                sx, sy, sh = sim.pose()
                rec.update(true_x=round(sx, 3), true_y=round(sy, 3), true_h=round(sh, 2))
            if events:
                rec["events"] = [e[1] | {"confirmed": e[2]} for e in events]
            if avoid is not None and avoid.events:
                rec["avoid"] = avoid.drain()
                stats["avoid"] = avoid.n_avoid
            trace.write(json.dumps(rec) + "\n")
            stats["ticks"] += 1
            if not a.quiet and now >= next_print:
                next_print = now + 1.0
                ds = " ".join(f"{dd['kind']}@{dd['bearing_deg']:+.0f}/{dd['range_m']:.1f}m" for dd in dets) or "-"
                print(f"{tr:6.1f}s  {brain.state:8s} {legs.current:4s} pose ({odo.x:.2f},{odo.y:.2f},{h:+.0f}) "
                      f"gyro {heading.heading_gyro_deg:+.0f} see {ds}  hive q{poster.pending} "
                      f"retry {poster.n['retries']}", flush=True)
    finally:
        try:
            bot.close()  # always rests the robot, first
        except Exception as e:  # noqa: BLE001
            print(f"node: error while resting the robot: {e}", file=sys.stderr, flush=True)
        try:
            if cam is not None:
                cam.close()
        except Exception as e:  # noqa: BLE001
            print(f"node: camera close: {e}", flush=True)
        # flush the memory worker's last export to the Hive
        time.sleep(0.2)
        while not memw.results.empty():
            poster.call("push_synapses", memw.results.get_nowait())
        memw.close()
        for w in (follower, framer):
            if w is not None:
                w.close()
        poster.close()
        trace.close()
        for sg, hd in old.items():
            try:
                signal.signal(sg, hd)
            except Exception:  # noqa: BLE001
                pass
        print(f"node {a.dog}: done; {stats}; hive calls {poster.n}; memory {memw.n}; trace {trace_path}", flush=True)
        if result is not None:
            result.update(stats=stats, poster=poster.n, memory=memw.n)
    return code


if __name__ == "__main__":
    sys.exit(main())
