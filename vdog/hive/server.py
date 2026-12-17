"""HiveFly shared-memory service: dogs post poses, sightings and learned synapse deltas;
the Hive fuses them into one firefighter map.

    python -m vdog.hive.server [--port 8800] [--layout room/layout.json] [--state results/hive_state.json]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

from vdog.hive.layout import Grid, explored_fraction, load_layout, route as grid_route

ASSIGN_MIN_CONF = 0.2
EXPLORE_HOLD_S = 25.0
EXPLORE_DONE_M = 0.6
FRAME_MAX_BYTES = 4_000_000

MERGE_RADIUS_M = 0.6
EXIT_MIN_CONF = 0.3
PATH_STEP_M = 0.1
PATH_MAX = 3000
STATE_PATH_MAX = 600
SYN_LOG_MAX = 500
MAP_HTML = os.path.join(os.path.dirname(__file__), "map", "index.html")


# ---------------------------------------------------------------- request models
class Pose(BaseModel):
    dog: str
    t: Optional[float] = None
    x: float
    y: float
    heading_deg: float = 0.0
    heading_gyro_deg: Optional[float] = None
    gait: Optional[str] = None
    battery_v: Optional[float] = None
    role: Optional[str] = None


class Visit(BaseModel):
    dog: str
    landmark_id: str
    t: Optional[float] = None


class Sighting(BaseModel):
    dog: str
    t: Optional[float] = None
    kind: str
    x: float
    y: float
    bearing_deg: Optional[float] = None
    range_m: Optional[float] = None
    confidence: float = 0.5


class Synapses(BaseModel):
    dog: str
    t: Optional[float] = None
    label: str = ""
    pattern: Optional[int] = None
    delta: dict = {}
    wiring: Optional[str] = None
    meta: dict = {}


# ---------------------------------------------------------------- state
def _conf_from(evidence: float, n_dogs: int) -> float:
    c = 1.0 - math.exp(-0.5 * evidence)
    if n_dogs >= 2:  # two independent dogs agree: halve the remaining doubt
        c = 1.0 - (1.0 - c) * 0.5
    return round(min(1.0, c), 3)


class HiveState:
    """Thread-safe in-memory Hive state, optionally persisted to JSON."""

    def __init__(self, layout: dict, state_path: Optional[str] = None):
        self.lock = threading.RLock()
        self.layout = layout
        self.grid = Grid(layout)
        self.state_path = state_path
        self.version = 0
        self._dirty = False
        self._stats_cache: tuple[int, dict] = (-1, {})
        self._clear()
        if state_path and os.path.exists(state_path):
            self.load(state_path)

    def _clear(self):
        self.dogs: dict[str, dict] = {}
        self.landmarks: list[dict] = []
        self.synapse_log: list[dict] = []
        self.seq = 0
        self.next_lm = 1
        self.sightings_per_dog: dict[str, int] = {}
        self.explore_goals: dict[str, dict] = {}

    def _touch(self):
        self.version += 1
        self._dirty = True

    # -- updates
    def pose(self, p: dict) -> dict:
        with self.lock:
            dog = str(p["dog"])
            d = self.dogs.setdefault(dog, {"path": []})
            for k in ("t", "x", "y", "heading_deg", "heading_gyro_deg", "gait", "battery_v", "role"):
                if p.get(k) is not None:
                    d[k] = p[k]
            d.setdefault("t", time.time())
            d["dog"] = dog
            path = d["path"]
            xy = [round(float(p["x"]), 3), round(float(p["y"]), 3)]
            if not path or math.dist(path[-1], xy) >= PATH_STEP_M - 1e-6:
                path.append(xy)
                if len(path) > PATH_MAX:  # downsample the old part, keep recent detail
                    d["path"] = path[:-500:2] + path[-500:]
            self._touch()
            return {"ok": True}

    def sighting(self, s: dict) -> dict:
        with self.lock:
            dog = str(s["dog"])
            kind = str(s["kind"])
            c = max(0.01, min(1.0, float(s.get("confidence") or 0.5)))
            x, y = float(s["x"]), float(s["y"])
            self.sightings_per_dog[dog] = self.sightings_per_dog.get(dog, 0) + 1
            best, bd = None, MERGE_RADIUS_M
            for lm in self.landmarks:
                if lm["kind"] != kind:
                    continue
                dd = math.dist((lm["x"], lm["y"]), (x, y))
                if dd <= bd:
                    best, bd = lm, dd
            if best is None:
                best = {"id": f"L{self.next_lm}", "kind": kind, "x": x, "y": y, "w": 0.0,
                        "evidence": 0.0, "n_sightings": 0, "dogs": [], "first_dog": dog,
                        "visited_by": [], "first_t": s.get("t") or time.time()}
                self.next_lm += 1
                self.landmarks.append(best)
            self._fuse(best, x, y, c, 1, [dog], s.get("t"))
            self._merge_close(best)
            self._touch()
            return {"ok": True, "landmark": self._pub_lm(best)}

    def _fuse(self, lm, x, y, w, n, dogs, t):
        tot = lm["w"] + w
        lm["x"] = round((lm["x"] * lm["w"] + x * w) / tot, 3)
        lm["y"] = round((lm["y"] * lm["w"] + y * w) / tot, 3)
        lm["w"] = tot
        lm["evidence"] += w
        lm["n_sightings"] += n
        for dg in dogs:
            if dg not in lm["dogs"]:
                lm["dogs"].append(dg)
        lm["dogs"].sort()
        lm["last_t"] = t or time.time()
        lm["confidence"] = _conf_from(lm["evidence"], len(lm["dogs"]))

    def _merge_close(self, lm):
        """After a landmark moves, absorb any same-kind neighbour now within the merge radius."""
        changed = True
        while changed:
            changed = False
            for o in self.landmarks:
                if o is lm or o["kind"] != lm["kind"]:
                    continue
                if math.dist((o["x"], o["y"]), (lm["x"], lm["y"])) <= MERGE_RADIUS_M:
                    self.landmarks.remove(o)
                    vb = lm.setdefault("visited_by", [])
                    for dg in o.get("visited_by", []):
                        if dg not in vb:
                            vb.append(dg)
                    lm["evidence"] += o["evidence"] - o["w"]  # _fuse adds o["w"] back
                    self._fuse(lm, o["x"], o["y"], o["w"], o["n_sightings"], o["dogs"], o.get("last_t"))
                    changed = True
                    break

    def push_synapses(self, m: dict) -> dict:
        with self.lock:
            self.seq += 1
            delta = m.get("delta") or {}
            idx = delta.get("idx") or []
            item = {"seq": self.seq, "dog": str(m["dog"]), "t": m.get("t") or time.time(),
                    "label": m.get("label", ""), "pattern": m.get("pattern"),
                    "wiring": m.get("wiring"), "meta": m.get("meta") or {},
                    "delta": delta, "n_weights": len(idx),
                    "shared_with": sorted(d for d in self.dogs if d != str(m["dog"]))}
            self.synapse_log.append(item)
            if len(self.synapse_log) > SYN_LOG_MAX:
                self.synapse_log = self.synapse_log[-SYN_LOG_MAX:]
            self._touch()
            return {"ok": True, "seq": self.seq}

    def pull_synapses(self, since: int = 0, not_from: Optional[str] = None) -> dict:
        with self.lock:
            items = [dict(i) for i in self.synapse_log
                     if i["seq"] > since and (not_from is None or i["dog"] != not_from)]
            return {"seq": self.seq, "items": items}

    def visit(self, v: dict) -> dict:
        with self.lock:
            dog, lid = str(v["dog"]), str(v["landmark_id"])
            for lm in self.landmarks:
                if lm["id"] == lid:
                    vb = lm.setdefault("visited_by", [])
                    if dog not in vb:
                        vb.append(dog)
                        vb.sort()
                    lm.setdefault("visits", []).append({"dog": dog, "t": v.get("t") or time.time()})
                    self.explore_goals.pop(dog, None)
                    self._touch()
                    return {"ok": True, "landmark": self._pub_lm(lm)}
            return {"ok": False, "error": f"no landmark {lid}"}

    def _dog_xy(self, dog: str):
        d = self.dogs.get(dog)
        if d and d.get("x") is not None:
            return float(d["x"]), float(d["y"])
        st = (self.layout.get("starts") or {}).get(dog) or {}
        return float(st.get("x", self.layout["width_m"] / 2)), float(st.get("y", self.layout["depth_m"] / 2))

    def _free(self, x: float, y: float) -> bool:
        ix, iy = self.grid.to_cell(x, y)
        return not bool(self.grid.blocked[iy, ix])

    def assign(self, dog: str, kind: str | None = None) -> dict:
        """Next target for ``dog``: nearest (by A* length) confident landmark it has not visited,
        preferring ones first seen by another dog; else an exploration goal in the half of the
        room this dog has covered less."""
        dog = str(dog)
        with self.lock:
            x, y = self._dog_xy(dog)
            best = None
            for lm in self.landmarks:
                if lm.get("confidence", 0) < ASSIGN_MIN_CONF or dog in lm.get("visited_by", []):
                    continue
                if kind and lm.get("kind") != kind:  # goal run: only this kind of landmark
                    continue
                r = grid_route(self.grid, x, y, [lm])
                if not r.get("path"):
                    continue
                mine = lm.get("first_dog", (lm["dogs"] or [dog])[0]) == dog
                key = (mine, r["length_m"] or 0.0)
                if best is None or key < best[0]:
                    best = (key, lm, r)
            if best is not None:
                _, lm, r = best
                return {"kind": "landmark", "landmark": self._pub_lm(lm),
                        "goal": [lm["x"], lm["y"]], "path": r["path"], "length_m": r["length_m"]}
            # explore: keep a goal for a while so the dog does not dither
            now = time.time()
            g = self.explore_goals.get(dog)
            if g and (now - g["t"] > EXPLORE_HOLD_S or math.dist(g["goal"], (x, y)) < EXPLORE_DONE_M):
                g = None
            if g is None:
                goal = self._explore_goal(dog, x, y)
                if goal is None:
                    return {"kind": "none", "landmark": None, "goal": None, "path": []}
                g = {"goal": goal, "t": now}
                self.explore_goals[dog] = g
            r = grid_route(self.grid, x, y, [{"x": g["goal"][0], "y": g["goal"][1]}])
            return {"kind": "explore", "landmark": None, "goal": list(g["goal"]),
                    "path": r.get("path") or [[round(x, 3), round(y, 3)], list(g["goal"])],
                    "length_m": r.get("length_m")}

    def _explore_goal(self, dog, x, y):
        W, Dp = float(self.layout["width_m"]), float(self.layout["depth_m"])
        path = (self.dogs.get(dog) or {}).get("path") or []
        horiz = W >= Dp  # split along the long side
        mid = W / 2 if horiz else Dp / 2
        lo = sum(1 for p in path if (p[0] if horiz else p[1]) < mid)
        hi = len(path) - lo
        me = x if horiz else y
        if lo == hi:
            low_half = me >= mid  # nothing known: the half the dog is not in
        else:
            low_half = lo < hi
        m = 0.4
        recent = list(path[-400:]) + [(x, y)]  # where the dog has been, and where it is
        cap = min(2.0, 0.4 * max(W, Dp))     # "far enough" from known ground
        cands = []
        step = 0.25
        xs = [m + i * step for i in range(int((W - 2 * m) / step) + 1)]
        ys = [m + i * step for i in range(int((Dp - 2 * m) / step) + 1)]
        for cx in xs:
            for cy in ys:
                c = cx if horiz else cy
                if (c < mid) != low_half or not self._free(cx, cy):
                    continue
                far = min(math.dist(p, (cx, cy)) for p in recent)
                cands.append((round(min(far, cap), 2), -math.dist((x, y), (cx, cy)), cx, cy))
        if not cands:
            return None
        cands.sort(reverse=True)
        _, _, cx, cy = cands[0]
        return [round(cx, 3), round(cy, 3)]

    def reset(self):
        with self.lock:
            self._clear()
            self._touch()

    # -- queries
    def _pub_lm(self, lm):
        out = {k: lm[k] for k in ("id", "kind", "x", "y", "confidence", "n_sightings", "dogs")}
        out["visited_by"] = list(lm.get("visited_by", []))
        out["first_dog"] = lm.get("first_dog", (lm.get("dogs") or [None])[0])
        return out

    def exits(self) -> list[dict]:
        with self.lock:
            return [self._pub_lm(l) for l in self.landmarks
                    if l["kind"] == "exit" and l["confidence"] >= EXIT_MIN_CONF]

    def route(self, x: float, y: float) -> dict:
        return grid_route(self.grid, x, y, self.exits())

    def stats(self) -> dict:
        with self.lock:
            if self._stats_cache[0] == self.version:
                return self._stats_cache[1]
            kinds: dict[str, int] = {}
            for l in self.landmarks:
                kinds[l["kind"]] = kinds.get(l["kind"], 0) + 1
            paths = [d["path"] for d in self.dogs.values()]
            st = {"landmarks": len(self.landmarks), "by_kind": kinds,
                  "explored_frac": round(explored_fraction(self.grid, paths), 4),
                  "sightings_per_dog": dict(self.sightings_per_dog),
                  "synapse_transfers": len(self.synapse_log),
                  "synapse_weights": sum(i["n_weights"] for i in self.synapse_log)}
            self._stats_cache = (self.version, st)
            return st

    def snapshot(self) -> dict:
        with self.lock:
            dogs = {}
            for k, d in self.dogs.items():
                dd = {kk: v for kk, v in d.items() if kk != "path"}
                p = d["path"]
                step = max(1, math.ceil(len(p) / STATE_PATH_MAX))
                dd["path"] = p[::step] + ([p[-1]] if p and (len(p) - 1) % step else [])
                dd.setdefault("role", "scout")
                dogs[k] = dd
            return {"version": self.version, "t": time.time(), "layout": self.layout,
                    "dogs": dogs, "landmarks": [self._pub_lm(l) for l in self.landmarks],
                    "synapse_log": [{k: i[k] for k in ("seq", "dog", "label", "t", "n_weights",
                                                        "pattern", "shared_with")}
                                    for i in self.synapse_log],
                    "stats": self.stats()}

    # -- persistence
    def save(self, path: Optional[str] = None):
        path = path or self.state_path
        if not path:
            return
        with self.lock:
            blob = {"dogs": self.dogs, "landmarks": self.landmarks, "synapse_log": self.synapse_log,
                    "seq": self.seq, "next_lm": self.next_lm,
                    "sightings_per_dog": self.sightings_per_dog, "saved_t": time.time()}
            data = json.dumps(blob)
            self._dirty = False
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write(data)
        os.replace(tmp, path)

    def load(self, path: str):
        try:
            with open(path) as f:
                b = json.load(f)
        except Exception:
            return
        with self.lock:
            self.dogs = b.get("dogs", {})
            self.landmarks = b.get("landmarks", [])
            self.synapse_log = b.get("synapse_log", [])
            self.seq = int(b.get("seq", 0))
            self.next_lm = int(b.get("next_lm", len(self.landmarks) + 1))
            self.sightings_per_dog = b.get("sightings_per_dog", {})
            self._touch()
            self._dirty = False

    def save_if_dirty(self):
        if self._dirty:
            try:
                self.save()
            except Exception as e:  # never kill the server over a disk hiccup
                print(f"[hive] save failed: {e}")


# ---------------------------------------------------------------- app
def create_app(layout_path: Optional[str] = "room/layout.json",
               state_path: Optional[str] = "results/hive_state.json") -> FastAPI:
    hive = HiveState(load_layout(layout_path), state_path)
    stop = threading.Event()

    def saver():
        while not stop.wait(1.0):
            hive.save_if_dirty()

    @asynccontextmanager
    async def lifespan(_app):
        threading.Thread(target=saver, daemon=True).start()
        yield
        stop.set()
        hive.save_if_dirty()

    app = FastAPI(title="HiveFly", lifespan=lifespan)
    app.state.hive = hive

    @app.get("/", response_class=HTMLResponse)
    def index():
        return FileResponse(MAP_HTML, media_type="text/html")

    @app.post("/pose")
    def post_pose(p: Pose):
        return hive.pose(p.model_dump() if hasattr(p, "model_dump") else p.dict())

    @app.post("/sighting")
    def post_sighting(s: Sighting):
        return hive.sighting(s.model_dump() if hasattr(s, "model_dump") else s.dict())

    @app.post("/synapses")
    def post_synapses(m: Synapses):
        return hive.push_synapses(m.model_dump() if hasattr(m, "model_dump") else m.dict())

    @app.get("/synapses")
    def get_synapses(since: int = 0, not_from: Optional[str] = None):
        return hive.pull_synapses(since, not_from)

    frames: dict[str, tuple[bytes, float]] = {}  # dog -> (latest JPEG, t); memory only

    @app.post("/visit")
    def post_visit(v: Visit):
        return hive.visit(v.model_dump() if hasattr(v, "model_dump") else v.dict())

    @app.post("/frame")
    async def post_frame(request: Request, dog: str = "A"):
        body = await request.body()
        if not body or len(body) > FRAME_MAX_BYTES:
            return JSONResponse({"ok": False, "error": "empty or too large"}, status_code=400)
        frames[str(dog)] = (body, time.time())
        return {"ok": True, "bytes": len(body)}

    @app.get("/frame.jpg")
    def get_frame(dog: str = "A"):
        f = frames.get(str(dog))
        if f is None:
            return Response(status_code=404)
        return Response(f[0], media_type="image/jpeg",
                        headers={"Cache-Control": "no-store", "X-Frame-T": f"{f[1]:.3f}"})

    @app.get("/assign")
    def get_assign(dog: str, kind: str | None = None):
        return hive.assign(dog, kind)

    @app.get("/state")
    def get_state():
        return hive.snapshot()

    @app.get("/route")
    def get_route(x: float, y: float):
        return hive.route(x, y)

    @app.post("/reset")
    def post_reset():
        hive.reset()
        hive.save_if_dirty()
        return {"ok": True}

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        last = -1
        try:
            while True:
                if hive.version != last:
                    last = hive.version
                    snap = await asyncio.to_thread(hive.snapshot)
                    await sock.send_text(json.dumps(snap))
                await asyncio.sleep(0.2)
        except (WebSocketDisconnect, RuntimeError, Exception):
            return

    return app


def main(argv=None):
    import uvicorn

    ap = argparse.ArgumentParser(description="HiveFly shared-memory server")
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--layout", default="room/layout.json")
    ap.add_argument("--state", default="results/hive_state.json")
    a = ap.parse_args(argv)
    app = create_app(a.layout, a.state)
    print(f"[hive] map: http://{a.host}:{a.port}/  state file: {a.state}")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
