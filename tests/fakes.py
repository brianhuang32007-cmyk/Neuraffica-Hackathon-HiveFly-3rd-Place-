"""Tiny stand-ins for Agent A/B's modules so the farm can be tested without Brian2."""

from __future__ import annotations

from dataclasses import dataclass

N_PATTERNS = 6


@dataclass
class FakeEp:
    duration: float = 5.0


@dataclass
class FakeRoomEpisode:
    pattern: int
    threat: bool
    ep: object


class FakeRoom:
    def __init__(self, seed: int, layout: dict | None = None):
        self.seed = seed
        self.harmless = {seed % N_PATTERNS, (seed + 1) % N_PATTERNS}

    def sample(self, n, rng):
        out = []
        for _ in range(n):
            p = int(rng.integers(N_PATTERNS))
            threat = (p not in self.harmless) and bool(rng.random() < 0.6)
            out.append(FakeRoomEpisode(p, threat, FakeEp(5.0)))
        return out


class FakeReflex:
    def __init__(self, name, seed=0):
        self.name, self.seed = name, seed


def make_reflex(name, seed=0):
    return FakeReflex(name, seed)


def classify_pattern(rep):
    return rep.pattern


def run_reflex(model, rep, gate=1.0):
    # threats look strong (3.0), harmless pass-bys fool the reflex (1.5), other safes are weak
    if rep.threat:
        score = 3.0
    elif rep.pattern % 2 == 0:
        score = 1.5
    else:
        score = 0.5
    trig = score > 1.0 * gate
    return {"triggered": trig, "reaction_ms": 100.0 * gate if trig else None,
            "hit": trig and rep.threat, "false_alarm": trig and not rep.threat}


class FakeMemory:
    """RoomMemory stand-in: table-like, 1 s of 'simulation' per presentation."""

    def __init__(self, wiring="flywire", condition="plastic", seed=0, n_patterns=6, model="lif"):
        self.condition = condition
        self.v = [1.0] * n_patterns
        self._sim = 0.0

    def present(self, pattern, outcome):
        self._sim += 1.0
        if outcome == "safe" and self.condition == "plastic":
            self.v[pattern] *= 0.7
        return self.v[pattern]

    def threat_value(self, pattern):
        return self.v[pattern]

    def gate(self, pattern):
        return 1.0 + 3.0 * (1.0 - self.v[pattern])

    def sim_seconds(self):
        return self._sim


class BrokenRoom:
    def __init__(self, seed, layout=None):
        raise RuntimeError("boom")


def get_deps():
    return {"Room": FakeRoom, "run_reflex": run_reflex, "make_reflex": make_reflex,
            "classify_pattern": classify_pattern, "RoomMemory": FakeMemory,
            "N_PATTERNS": N_PATTERNS}
