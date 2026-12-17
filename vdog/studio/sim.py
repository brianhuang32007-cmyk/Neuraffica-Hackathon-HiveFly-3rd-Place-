"""2-D top-down simulation of the robot's post, driven by the kit's episodes.

Geometry (metres, x to the right, y up, robot heading in degrees, 0 = +x, 90 = +y):
the room is a rectangle with obstacle boxes; the robot stands at its post with a two-channel
IR sensor on its nose (two beams, +-15 deg, 0.12 m range = the kit's D_FAR). Each pattern
arrives along a fixed lane (head-on, from the front-left or from the front-right).

Consistency with the sensor trace: the object's distance from the sensor along its lane IS
the episode's nearer-channel distance ``min(d_l, d_r)`` from the kit at every sample. The kit
clamps that distance at 0.40 m before the approach starts and after the object leaves; the
sensor is blind beyond 0.12 m, so out there we extend the motion at the episode's own speed
(coming in) and retreat speed (going out), capped by the free lane length. Every sample where
the sensor responds is therefore exactly the kit's distance.

The reflex is run exactly as ``vdog.reflex.run_reflex`` runs it (``gated`` + the kit's
``run_episode`` + ``score_episode``), so trigger times in the timeline are the reflex's.
After a trigger the robot backs away along -heading (the escape motion); the object keeps
its lane positions in the room frame.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from flybrain_models.escape import EscapeCircuit
from flybrain_models.escape_tasks import WARMUP_S, run_episode, score_episode

from ..episodes import PATTERNS, RoomEpisode, proximity
from ..reflex import gated

D_CLAMP = 0.40  # kit's "far" distance in its distance profiles
BEAM_RANGE = 0.12  # kit D_FAR
BEAM_HALF_ANGLE = 15.0
LANE_ANGLE = {0: 0.0, 1: 35.0, -1: -35.0}  # relative to heading: head-on, front-left, front-right
RETREAT_SPEED = {"stop_short": 0.4, "approach": 0.5}  # kit profile constants
BACK_DIST = 0.35  # metres the robot backs away on an escape
BACK_TAU = 0.12  # s, time constant of the back-away
BACK_HOLD = 1.2  # s spent backed off before returning
RETURN_SPEED = 0.25  # m/s back to the post
OBJECT = {  # what each pattern looks like in the room
    "headon_fast_contact": ("hand", "thrown box / hand"),
    "left_contact": ("tine", "forklift tine"),
    "right_slow_contact": ("jack", "pallet jack"),
    "left_cart_stops_short": ("cart", "cart"),
    "right_door_swing": ("door", "door edge"),
    "headon_stop_short": ("person", "worker"),
}

DEFAULT_LAYOUT = {
    "width_m": 8.0,
    "depth_m": 6.0,
    "boxes": [
        {"x": 0.3, "y": 4.6, "w": 3.2, "h": 0.9, "label": "shelving A"},
        {"x": 4.6, "y": 4.6, "w": 3.1, "h": 0.9, "label": "shelving B"},
        {"x": 0.3, "y": 0.3, "w": 1.6, "h": 1.2, "label": "pallets"},
        {"x": 6.4, "y": 0.3, "w": 1.3, "h": 1.0, "label": "charger"},
    ],
    "robot": {"x": 4.0, "y": 1.6, "heading_deg": 90.0},
}


def load_layout(path: str | Path | None = "room/layout.json") -> dict:
    """``room/layout.json`` if it exists (same schema as DEFAULT_LAYOUT), else the default."""
    if path is not None and Path(path).exists():
        lay = json.loads(Path(path).read_text())
        out = dict(DEFAULT_LAYOUT)
        out.update({k: lay[k] for k in ("width_m", "depth_m", "boxes", "robot") if k in lay})
        out["boxes"] = [dict(b, label=b.get("label", "")) for b in out["boxes"]]
        return out
    return json.loads(json.dumps(DEFAULT_LAYOUT))


def _unit(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([math.cos(a), math.sin(a)])


def sensor_pos(layout: dict) -> np.ndarray:
    r = layout["robot"]
    return np.array([r["x"], r["y"]]) + 0.15 * _unit(r["heading_deg"])


def lane_dir(layout: dict, side: int) -> np.ndarray:
    """Unit vector from the sensor out along the lane the object arrives on."""
    return _unit(layout["robot"]["heading_deg"] + LANE_ANGLE[side])


def _inside_box(p: np.ndarray, b: dict, pad: float = 0.0) -> bool:
    return (b["x"] - pad <= p[0] <= b["x"] + b["w"] + pad) and (b["y"] - pad <= p[1] <= b["y"] + b["h"] + pad)


def lane_length(layout: dict, side: int, max_len: float = 3.5, margin: float = 0.25) -> float:
    """Free distance from the sensor along the lane before a wall or box (minus a margin)."""
    s, u = sensor_pos(layout), lane_dir(layout, side)
    W, D = layout["width_m"], layout["depth_m"]
    step = 0.02
    d = 0.0
    while d < max_len:
        p = s + (d + step) * u
        if not (0 <= p[0] <= W and 0 <= p[1] <= D) or any(_inside_box(p, b) for b in layout["boxes"]):
            break
        d += step
    return max(D_CLAMP + 0.05, d - margin)


def object_distance(rep: RoomEpisode, cap: float) -> np.ndarray:
    """Object distance from the sensor at every sample: the kit's nearer-channel distance,
    extended beyond the kit's 0.40 m clamp at the episode's approach / retreat speed."""
    ep = rep.ep
    t = ep.t
    d = np.minimum(ep.d_l, ep.d_r).astype(float).copy()
    near = np.flatnonzero(d < D_CLAMP - 1e-9)
    if len(near) == 0:
        return np.minimum(d, cap)
    i0, i1 = int(near[0]), int(near[-1])
    v_in = max(float(ep.speed), 0.05)
    # approach start (continuous): where the kit's straight-line approach leaves 0.40 m
    t_start = t[i0] - (D_CLAMP - d[i0]) / v_in
    pre = np.arange(len(t)) < i0
    d[pre] = D_CLAMP + v_in * np.maximum(t_start - t[pre], 0.0)
    if i1 < len(t) - 1:
        v_out = RETREAT_SPEED.get(ep.kind, 0.4)
        t_out = t[i1] + (D_CLAMP - d[i1]) / v_out
        post = np.arange(len(t)) > i1
        d[post] = D_CLAMP + v_out * np.maximum(t[post] - t_out, 0.0)
    return np.minimum(d, cap)


def robot_backoff(t: np.ndarray, triggers: list[float]) -> np.ndarray:
    """How far (m) the robot has backed off its post at each sample, given trigger times."""
    off = np.zeros_like(t, dtype=float)
    trig = sorted(x for x in triggers if x >= WARMUP_S)
    for i, ti in enumerate(t):
        cur, last = 0.0, None
        for tt in trig:
            if tt <= ti:
                last = tt
        if last is not None:
            # level reached at the moment of this trigger (previous motion), then back further
            prev = [x for x in trig if x < last]
            start = _backoff_at(last, prev) if prev else 0.0
            dt = ti - last
            if dt <= BACK_HOLD:
                cur = start + (BACK_DIST - start) * (1 - math.exp(-dt / BACK_TAU))
            else:
                peak = start + (BACK_DIST - start) * (1 - math.exp(-BACK_HOLD / BACK_TAU))
                cur = max(0.0, peak - RETURN_SPEED * (dt - BACK_HOLD))
        off[i] = cur
    return off


def _backoff_at(ti: float, trig: list[float]) -> float:
    return float(robot_backoff(np.array([ti]), trig)[0])


def model_base_threshold(model) -> float:
    """Threshold of the model's drive, ungated (EscapeCircuit drive is GF rate / GF threshold)."""
    return 1.0 if isinstance(model, EscapeCircuit) else float(model.threshold)


def run_timeline(model, rep: RoomEpisode, gate: float = 1.0) -> dict:
    """Run the reflex on one episode exactly as ``run_reflex`` does and keep the per-step
    trace. ``level`` is on the ungated scale (for the circuit: max over the two giant fibres
    of rate / own fitted threshold), so the gate shows as a raised ``threshold`` line."""
    gate = float(gate)
    with gated(model, gate):
        res = run_episode(model, rep.ep)
    s = score_episode(rep.ep, res)
    circuit = isinstance(model, EscapeCircuit)
    level = np.asarray(res["drive"], float) * (gate if circuit else 1.0)
    thr = model_base_threshold(model) * gate
    trig = [float(x) for x in res["triggers"] if x >= WARMUP_S]
    reaction = None
    if s["hit"]:
        reaction = 1000.0 * s["latency"]
    elif trig and rep.ep.t_gt is not None:
        reaction = 1000.0 * (trig[0] - rep.ep.t_gt)
    # label every scored trigger: the first one in the hit window of a threat is the catch
    labels = []
    caught = False
    for x in trig:
        ok = (rep.threat and rep.ep.t_gt is not None and not caught
              and rep.ep.t_gt - 0.1 <= x <= rep.ep.t_gt + 1.0)
        caught |= ok
        labels.append("catch" if ok else "false_alarm")
    if rep.threat:
        outcome = "catch" if s["hit"] else "miss"
    else:
        outcome = "false_alarm" if trig else "ignored"
    t = rep.ep.t
    step_idx = [int(np.searchsorted(t, x)) for x in trig]
    return {
        "gate": gate,
        "level": level,
        "threshold": thr,
        "triggers": trig,
        "trigger_steps": step_idx,
        "trigger_labels": labels,
        "backoff": robot_backoff(t, trig),
        "outcome": outcome,
        "run": {
            "triggered": bool(trig),
            "reaction_ms": reaction,
            "hit": bool(s["hit"]),
            "false_alarm": s["false_alarms"] > 0,
            "n_false_alarms": int(s["false_alarms"]),
            "scored_s": float(s["scored_s"]),
        },
    }


def episode_track(rep: RoomEpisode, layout: dict) -> dict:
    """Object path and sensor readings for one episode."""
    spec = PATTERNS[rep.pattern]
    cap = lane_length(layout, spec["side"])
    d = object_distance(rep, cap)
    s, u = sensor_pos(layout), lane_dir(layout, spec["side"])
    xy = s[None, :] + d[:, None] * u[None, :]
    pl, pr = proximity(rep.ep)
    icon, label = OBJECT.get(spec["name"], ("box", "object"))
    return {
        "pattern": rep.pattern,
        "name": spec["name"],
        "story": spec["story"],
        "kind": rep.ep.kind,
        "side": spec["side"],
        "threat": bool(rep.threat),
        "speed": float(rep.ep.speed),
        "t_gt": rep.ep.t_gt,
        "t": rep.ep.t,
        "d": d,
        "x": xy[:, 0],
        "y": xy[:, 1],
        "pl": pl,
        "pr": pr,
        "icon": icon,
        "object": label,
    }


def simulate(episodes: list[RoomEpisode], model, gates: dict | None = None,
             layout: dict | None = None) -> list[dict]:
    """Timeline for a list of episodes under one reflex + gates ({pattern: gate}).
    Each item: the episode track (object x/y, d, left/right proximity) plus the reflex trace
    (level, threshold, triggers, trigger steps and labels, robot back-off, outcome)."""
    layout = layout or load_layout()
    gates = gates or {}
    out = []
    for rep in episodes:
        tr = episode_track(rep, layout)
        tr.update(run_timeline(model, rep, gates.get(rep.pattern, 1.0)))
        out.append(tr)
    return out
