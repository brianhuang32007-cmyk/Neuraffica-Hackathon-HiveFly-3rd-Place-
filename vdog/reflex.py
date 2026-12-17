"""Reflex models from the kit, with a per-episode threshold gate, and room-level scoring.

``gate`` multiplies the model's trigger threshold(s) for one episode (>1 = harder to
trigger): for the EscapeCircuit both giant-fibre thresholds, for the baselines their single
threshold. Scoring is the kit's ``score_episode`` (hit window, warm-up, false-alarm time).
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
from flybrain_models.escape import EscapeCircuit, LoomingRateThreshold, ProximityThreshold
from flybrain_models.escape_tasks import WARMUP_S, run_episode, score_episode

from .episodes import RoomEpisode

# The circuit is a 351x351 mat-vec per sub-step: multithreaded BLAS makes it ~10x slower
# (thread overhead, worse under load). Pin BLAS to one thread process-wide; run episodes
# in parallel processes instead.
try:
    from threadpoolctl import threadpool_limits

    threadpool_limits(1, user_api="blas")
except Exception:  # pragma: no cover
    pass

REFLEXES = ("fly", "rewired", "random", "distance", "speed")


def make_reflex(name: str, seed: int = 0):
    """"fly" = FlyWire connectome; "rewired"/"random" = the kit's controls with the
    connectome's fitted scalars (kit convention); "distance" = ProximityThreshold;
    "speed" = LoomingRateThreshold."""
    if name == "fly":
        return EscapeCircuit.from_pack("escape", variant="connectome", seed=seed)
    if name in ("rewired", "random"):
        return EscapeCircuit.from_pack("escape", variant=name, seed=seed)
    if name == "distance":
        return ProximityThreshold()
    if name == "speed":
        return LoomingRateThreshold()
    raise ValueError(f"unknown reflex {name!r}; have {REFLEXES}")


@contextmanager
def gated(model, gate: float):
    gate = float(gate)
    if isinstance(model, EscapeCircuit):
        old = model.gf_thresholds
        model.gf_thresholds = (old[0] * gate, old[1] * gate)
        try:
            yield model
        finally:
            model.gf_thresholds = old
    else:
        old = model._trigger.threshold
        model._trigger.threshold = old * gate
        try:
            yield model
        finally:
            model._trigger.threshold = old


def run_reflex(model, rep: RoomEpisode, gate: float = 1.0) -> dict:
    """Returns {"triggered", "reaction_ms", "hit", "false_alarm"} plus "n_false_alarms" and
    "scored_s" (for per-minute rates). reaction_ms = hit latency after the sensor first sees
    the object (kit t_gt); for a false alarm, first trigger minus t_gt if defined."""
    with gated(model, gate):
        res = run_episode(model, rep.ep)
    s = score_episode(rep.ep, res)
    trig = [t for t in res["triggers"] if t >= WARMUP_S]
    reaction = None
    if s["hit"]:
        reaction = 1000.0 * s["latency"]
    elif trig and rep.ep.t_gt is not None:
        reaction = 1000.0 * (trig[0] - rep.ep.t_gt)
    return {
        "triggered": bool(trig),
        "reaction_ms": reaction,
        "hit": bool(s["hit"]),
        "false_alarm": s["false_alarms"] > 0,
        "n_false_alarms": int(s["false_alarms"]),
        "scored_s": float(s["scored_s"]),
    }


def evaluate(model, episodes: list[RoomEpisode], gates: dict | None = None) -> dict:
    """catch_rate over threat episodes; false alarms per minute of scored non-threat time
    (kit convention: threat episodes contribute their time outside the hit window);
    reaction_ms = mean hit latency."""
    gates = gates or {}
    hits, n_thr, fa, secs, lat = 0, 0, 0, 0.0, []
    for rep in episodes:
        r = run_reflex(model, rep, gates.get(rep.pattern, 1.0))
        if rep.threat:
            n_thr += 1
            hits += r["hit"]
            if r["hit"]:
                lat.append(r["reaction_ms"])
        fa += r["n_false_alarms"]
        secs += r["scored_s"]
    return {
        "catch_rate": hits / n_thr if n_thr else float("nan"),
        "false_alarms_per_min": fa / (secs / 60.0) if secs else float("nan"),
        "reaction_ms": float(np.mean(lat)) if lat else float("nan"),
    }
