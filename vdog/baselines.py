"""Standard-baseline memories with the same interface as vdog.brain.RoomMemory.

TableMemory gets exactly the information the VirtualDish memory gets (one labelled presentation
per training episode, keyed by the classified pattern) and keeps a running per-pattern estimate
of P(threat). NoMemory never gates (the ungated reflex).
"""

from __future__ import annotations

import numpy as np


class TableMemory:
    """Running per-pattern estimate of P(threat).

    threat_value(p) = (threats + 1) / (threats + safes + 1): a posterior mean with one pseudo
    "threat" observation, so an untrained pattern reads 1.0 (assume dangerous) and every safe
    outcome lowers it (1 safe -> 0.5, 4 safes -> 0.2). A single threat outcome pulls it back up.
    gate(p) = 1 + k * (1 - threat_value(p)), so untrained -> 1.0 and learned-safe -> up to 1 + k.
    """

    def __init__(self, n_patterns: int = 6, k: float = 3.0, prior_threat: float = 1.0, **_ignored):
        self.n_patterns = int(n_patterns)
        self.k = float(k)
        self.prior_threat = float(prior_threat)
        self.safe = np.zeros(self.n_patterns)
        self.threat = np.zeros(self.n_patterns)

    def present(self, pattern: int, outcome: str | None) -> float:
        p = int(pattern)
        if outcome == "safe":
            self.safe[p] += 1
        elif outcome == "threat":
            self.threat[p] += 1
        return self.threat_value(p)

    def threat_value(self, pattern: int) -> float:
        p = int(pattern)
        a = self.threat[p] + self.prior_threat
        return float(a / (a + self.safe[p]))

    def gate(self, pattern: int) -> float:
        return float(1.0 + self.k * (1.0 - self.threat_value(pattern)))

    def weights(self) -> np.ndarray:
        return np.array([self.threat_value(p) for p in range(self.n_patterns)])

    def sim_seconds(self) -> float:
        return 0.0


class NoMemory:
    """No room memory: the reflex is never gated."""

    def __init__(self, n_patterns: int = 6, **_ignored):
        self.n_patterns = int(n_patterns)

    def present(self, pattern: int, outcome: str | None) -> float:
        return 1.0

    def threat_value(self, pattern: int) -> float:
        return 1.0

    def gate(self, pattern: int) -> float:
        return 1.0

    def weights(self) -> np.ndarray:
        return np.ones(self.n_patterns)

    def sim_seconds(self) -> float:
        return 0.0
