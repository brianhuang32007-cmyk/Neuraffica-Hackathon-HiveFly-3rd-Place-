"""Share learned mushroom-body synapses between two robot dogs.

A dog's memory is a ``RoomMemoryDAN`` (vdog/brain_dan.py). What it learns lives in
the KC->MBON weights (``dish.weights("da")``). ``export_delta`` sends the sparse
*relative* change of those weights, dw = w / w_init - 1, for every synapse that
moved by more than ``min_abs``. ``import_delta`` writes it into another dog's brain
through the dish's own weight setter (``dish.set_weights("da", ...)``):

    w_B = w_init_B * (1 + dw)

Relative change transfers between brains whose synapse lists match. Two brains
match when they share the wiring and the graph seed (``graph_seed``: for
"shuffled"/"random" it picks the graph, for every wiring it also picks the MEA
layout, because the dish uses ``wiring_seed`` for the electrode layout). Their
noise seeds (Brian2 seed, detection noise, drift) may differ. Measured: with the
same wiring + graph_seed and different noise seeds the synapse lists and initial
weights are identical (see ``tests/test_share.py``).

``RoomMemoryDAN`` ties ``wiring_seed`` and the pattern->electrode assignment to its
one ``seed``. ``make_brain`` separates them: ``noise_seed`` (the dish seed),
``graph_seed`` (wiring_seed) and ``pattern_seed`` (which electrodes encode which
landmark). Two dogs that share memories must share ``graph_seed`` and
``pattern_seed`` so "exit" is the same electrodes on both.

Modes:
  replace: B's relative weights become A's (synapses not in the delta reset to init)
  merge:   element-wise minimum of relative weight (most-depressed wins), so two
           dogs' learning combines without double counting; idempotent.
"""
from __future__ import annotations

import json
import threading

import numpy as np

LANDMARKS = {"exit": 0, "extinguisher": 1, "hazard": 2}
_BUILD_LOCK = threading.Lock()


def make_brain(wiring: str = "flywire", noise_seed: int = 0, graph_seed: int = 0,
               pattern_seed: int = 0, n_patterns: int = 6, k_per_pattern: int = 2,
               **kw):
    """A RoomMemoryDAN whose graph/MEA (graph_seed), pattern->electrode map
    (pattern_seed) and simulation noise (noise_seed) are set independently.

    Needs the VirtualDish simulator (imported here, not at module level, so the delta
    maths and the "frozen" memory used on the robots work without it)."""
    import vdog.brain as _brain
    from vdog.brain_dan import RoomMemoryDAN
    from virtualdish.tasks import base

    orig = _brain.DishConfig

    def cfg_with_graph_seed(*a, **k):
        k["wiring_seed"] = graph_seed
        return orig(*a, **k)

    with _BUILD_LOCK:
        _brain.DishConfig = cfg_with_graph_seed
        try:
            m = RoomMemoryDAN(wiring=wiring, seed=noise_seed, n_patterns=n_patterns,
                              k_per_pattern=k_per_pattern, **kw)
        finally:
            _brain.DishConfig = orig
    assert m.dish.cfg.wiring_seed == graph_seed and m.dish.cfg.seed == noise_seed
    # shared electrode assignment (same rule as RoomMemory, seeded by pattern_seed)
    sens = base.sensory_electrodes(m.dish, n_patterns * k_per_pattern)
    pick = np.random.default_rng(pattern_seed).permutation(sens)
    m.electrodes = [np.sort(pick[i * k_per_pattern:(i + 1) * k_per_pattern])
                    for i in range(n_patterns)]
    m.graph_seed, m.pattern_seed, m.noise_seed = graph_seed, pattern_seed, noise_seed
    return m


def _rel(mem) -> np.ndarray:
    w = mem.dish.weights("da")
    w0 = mem.w_init
    return np.where(w0 > 0, w / np.maximum(w0, 1e-30), 1.0)


def export_delta(mem, min_abs: float = 1e-6, label: str | None = None) -> dict:
    """Sparse relative KC->MBON weight change of ``mem`` vs its own initial weights."""
    dw = _rel(mem) - 1.0
    idx = np.flatnonzero(np.abs(dw) > min_abs)
    d = {"idx": [int(i) for i in idx],
         "dw": [round(float(x), 7) for x in dw[idx]],
         "n_syn": int(len(dw)),
         "wiring": str(mem.wiring),
         "seed": int(getattr(mem, "noise_seed", mem.seed)),
         "graph_seed": int(getattr(mem, "graph_seed", mem.seed)),
         "pattern_seed": int(getattr(mem, "pattern_seed", mem.seed))}
    if label is not None:
        d["label"] = label
    return d


def delta_size(delta: dict) -> dict:
    """Size report: changed synapses, total synapses, JSON bytes."""
    return {"n_changed": len(delta["idx"]), "n_syn": int(delta["n_syn"]),
            "frac_changed": len(delta["idx"]) / max(int(delta["n_syn"]), 1),
            "json_bytes": len(json.dumps(delta, separators=(",", ":")).encode())}


def delta_rel(delta: dict) -> np.ndarray:
    """Dense relative weight vector (1 + dw) implied by a delta."""
    r = np.ones(int(delta["n_syn"]))
    if delta["idx"]:
        r[np.asarray(delta["idx"], int)] += np.asarray(delta["dw"], float)
    return r


def check_compatible(mem, delta: dict) -> None:
    n = len(mem.w_init)
    if int(delta["n_syn"]) != n:
        raise ValueError(f"delta has {delta['n_syn']} synapses, brain has {n}")
    if delta.get("wiring") not in (None, mem.wiring):
        raise ValueError(f"delta wiring {delta['wiring']!r} != brain wiring {mem.wiring!r}")
    gs = delta.get("graph_seed")
    if gs is not None and mem.wiring != "flywire" and gs != getattr(mem, "graph_seed", gs):
        raise ValueError("delta comes from a different graph (graph_seed)")


def import_delta(mem, delta: dict, mode: str = "replace") -> dict:
    """Apply a delta to ``mem`` via ``dish.set_weights``. Returns a short report."""
    if mode not in ("replace", "merge"):
        raise ValueError("mode must be 'replace' or 'merge'")
    check_compatible(mem, delta)
    r_in = delta_rel(delta)
    r = r_in if mode == "replace" else np.minimum(_rel(mem), r_in)
    w = mem.w_init * r
    mem.dish.set_weights("da", w)
    return {"mode": mode, "n_applied": len(delta["idx"]),
            "mean_rel_after": float(r.mean()), "min_rel_after": float(r.min())}


def reset_weights(mem) -> None:
    mem.dish.set_weights("da", mem.w_init.copy())
