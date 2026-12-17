"""Recurring approach patterns seen by the robot's two-channel IR proximity sensor.

Every pattern is a (kind, side, speed range) combination built with the Neuraffica kit's
``escape_tasks.make_episode``. Kinds come from the kit: ``approach`` ends in contact (a threat
when >= 0.3 m/s); ``stop_short`` comes in fast and stops 8.5-11 cm away (then backs off after
1 s); ``hover`` drifts in slowly and stays in the sensor band with tremor. Harmless patterns
were chosen because the ungated fly circuit false-alarms on them (see ``scripts/room_demo.py``
for the measured per-pattern trigger rates).

All patterns are distinguishable from the first 150 ms after the sensor first responds (side
from the left/right balance, speed from the proximity rate, stop-short from the level reached),
so a memory can name the pattern before the reflex has to decide.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from flybrain_models.escape import raw_to_proximity
from flybrain_models.escape_tasks import WARMUP_S, Episode, make_episode

RATE_HZ = 28.0  # the robot's IR sensor over USB (kit's measured rate)
NOISE = "normal"
ONSET = 0.03  # proximity level that counts as "the sensor sees something"

# pattern id -> spec. side: +1 robot's left, -1 right, 0 head-on.
PATTERNS: tuple[dict, ...] = (
    {"name": "headon_fast_contact", "kind": "approach", "side": 0, "speed": (0.8, 1.4),
     "story": "something comes straight at the robot fast and hits it"},
    {"name": "left_contact", "kind": "approach", "side": 1, "speed": (0.45, 0.8),
     "story": "a forklift tine swings in from the left into contact"},
    {"name": "right_slow_contact", "kind": "approach", "side": -1, "speed": (0.3, 0.42),
     "story": "a pallet jack creeps in from the right into contact"},
    {"name": "left_cart_stops_short", "kind": "stop_short", "side": 1, "speed": (0.8, 1.4),
     "story": "a cart that always passes close on the left and stops short"},
    {"name": "right_door_swing", "kind": "stop_short", "side": -1, "speed": (1.0, 1.5),
     "story": "a door that swings near on the right, then retreats"},
    {"name": "headon_stop_short", "kind": "stop_short", "side": 0, "speed": (0.6, 1.2),
     "story": "a worker walks up head-on and stops in front of the robot"},
)
N_PATTERNS = len(PATTERNS)
THREAT_PATTERNS = frozenset(i for i, p in enumerate(PATTERNS) if p["kind"] == "approach")


@dataclass
class RoomEpisode:
    pattern: int  # recurring pattern class in this room, 0..N_PATTERNS-1
    threat: bool  # True if it ends in contact
    ep: Episode  # the kit's escape_tasks.Episode (two-channel IR proximity trace)


def make_pattern_episode(pattern: int, rng: np.random.Generator) -> RoomEpisode:
    p = PATTERNS[pattern]
    speed = float(rng.uniform(*p["speed"]))
    ep = make_episode(p["kind"], rng, RATE_HZ, NOISE, speed=speed, side=p["side"])
    return RoomEpisode(pattern=int(pattern), threat=bool(ep.threat), ep=ep)


def proximity(ep: Episode) -> tuple[np.ndarray, np.ndarray]:
    pl = np.array([raw_to_proximity(x) for x in ep.raw_l])
    pr = np.array([raw_to_proximity(x) for x in ep.raw_r])
    return pl, pr


def onset_index(ep: Episode) -> int:
    """First scored sample where either channel sees something (last sample if none)."""
    pl, pr = proximity(ep)
    on = np.flatnonzero((np.maximum(pl, pr) > ONSET) & (ep.t >= WARMUP_S))
    return int(on[0]) if len(on) else len(ep.t) - 1


def pattern_features(rep: RoomEpisode | Episode, window_s: float = 0.15) -> np.ndarray:
    """Early-window features from onset to onset + window_s:
    [mean prox L, mean prox R, max prox L, max prox R, max d(prox)/dt L, max d(prox)/dt R]."""
    ep = rep.ep if isinstance(rep, RoomEpisode) else rep
    pl, pr = proximity(ep)
    i0 = onset_index(ep)
    t0 = ep.t[i0]
    idx = np.flatnonzero((ep.t >= t0) & (ep.t <= t0 + window_s))
    a, b = max(i0 - 1, 0), idx[-1] + 1
    dt = np.maximum(np.diff(ep.t[a:b]), 1e-6)
    rl = np.diff(pl[a:b]) / dt if b - a > 1 else np.zeros(1)
    rr = np.diff(pr[a:b]) / dt if b - a > 1 else np.zeros(1)
    return np.array([pl[idx].mean(), pr[idx].mean(), pl[idx].max(), pr[idx].max(),
                     rl.max(), rr.max()])


@lru_cache(maxsize=4)
def _centroids(window_s: float = 0.15, n_per: int = 60, seed: int = 9999):
    """Per-class diagonal Gaussian (naive Bayes, equal priors) fitted on a fixed calibration
    set (seed disjoint from rooms in normal use); rates in log space, plus L/R asymmetry."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for p in range(N_PATTERNS):
        for _ in range(n_per):
            X.append(_tf(pattern_features(make_pattern_episode(p, rng), window_s)))
            y.append(p)
    X, y = np.array(X), np.array(y)
    M = np.array([X[y == p].mean(0) for p in range(N_PATTERNS)])
    S = np.array([X[y == p].std(0) for p in range(N_PATTERNS)]) + 0.02
    return M, S


def _tf(f: np.ndarray) -> np.ndarray:
    asym = (f[0] - f[1]) / (f[0] + f[1] + 0.05)
    return np.array([f[2], f[3], np.log1p(max(f[4], 0.0)), np.log1p(max(f[5], 0.0)), asym])


def classify_pattern(rep: RoomEpisode | Episode, window_s: float = 0.15) -> int:
    """Recover the pattern id from the first ~150 ms after onset (naive Bayes)."""
    M, S = _centroids(window_s)
    x = _tf(pattern_features(rep, window_s))
    return int(np.argmin((((x - M) / S) ** 2 + 2 * np.log(S)).sum(1)))


def classifier_accuracy(n_per: int = 50, seed: int = 123, window_s: float = 0.15) -> float:
    rng = np.random.default_rng(seed)
    ok = n = 0
    for p in range(N_PATTERNS):
        for _ in range(n_per):
            ok += classify_pattern(make_pattern_episode(p, rng), window_s) == p
            n += 1
    return ok / n
