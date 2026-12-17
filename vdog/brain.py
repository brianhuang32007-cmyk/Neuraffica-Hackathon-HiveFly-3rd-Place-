"""RoomMemory: a VirtualDish mushroom body that learns which approach patterns are harmless.

Built on VirtualDish (``virtualdish`` package, main branch) and reusing its task
plumbing: ``tasks.base.sensory_electrodes`` picks the KC-rich electrodes,
``Dish.mea_stim.train`` stimulates them exactly as ``tasks.pattern_recognition``
does (250 ms, 40 Hz, 12 mV), dopamine goes in through ``Dish.dopamine`` (the
dopamine port) 50 ms after stimulus onset, and learning is switched with
``Dish.set_learning(da=...)``. The plasticity is the dish's own three-factor rule
(``network.plasticity``, da_mode "pre"): Kenyon cells active
while dopamine is present get their KC->MBON synapses depressed.

Patterns. Each of ``n_patterns`` patterns owns ``k_per_pattern`` sensory
electrodes (the top ``n_patterns * k`` KC-rich electrodes, split by a seeded
permutation; electrodes are never shared). Stimulating them recruits a sparse
KC set, like an odor.

Trial (``present``), 0.5 s simulated (+ washout after safe trials, see below):
  t = 0       40 Hz train on the pattern's electrodes for 250 ms
  t = 50 ms   "safe": dopamine port pulse (amount ``da_amount``); "threat": none
  t = 0..300  response window: per-neuron spike counts are taken from the dish
  t = 500     end of trial (inter-trial interval included)
``outcome=None`` is a test trial with ``set_learning(da=0)`` (which also freezes
the slow recovery term), so tests never change weights.
A paired "safe" trial is framed by stimulus-free time (learning on): 1.0 s
before it, so the previous pattern's KC trace (tau 0.3 s) is down to ~1.3% when
the dopamine arrives, and 1.25 s after it, so the port dopamine (tau_D 0.4 s) is
down to ~1.4% before the next pattern. Without this framing, 0.5 s back-to-back
trials smear the dopamine onto the neighbouring patterns and the memory is not
cue-specific (measured, flywire seed 0, 20+20 alternating trials: threat-pattern
weight ratio 0.65 vs safe 0.55 with no framing; 0.78 vs 0.59 with washout only).
Threat and test trials are plain 0.5 s.
Condition "unpaired": the same dopamine dose is delivered in a separate
stimulus-free window (1.0 s quiet, dopamine, 1.5 s quiet) before the stimulus,
so it never coincides with the pattern's KC trace (tau 0.3 s) - it only meets
spontaneous KC activity. "plasticity_off": the dopamine rule's learning rate is 0
throughout, everything else identical.

Readout (what ``present`` returns and what ``threat_value`` uses).
Earlier work found MBON spike counts noisy trial-to-trial (the 12 sensory
electrodes give 14..450 MBON spikes per trial with ~30% CV) while KC->MBON
weights move reliably. So the readout is the MBON *synaptic drive*: for the KC
spike counts k measured in the response window,
    drive = sum over KC->MBON synapses s of k[pre(s)] * w(s)
i.e. the total excitatory input the MBONs receive from that pattern. It is read
at the MBONs directly, no electrodes involved.

``threat_value(pattern)`` = drive with the current weights / drive with the
pre-training weights, for the same KC response. By default the KC response is
the pattern's mean KC spike-count profile measured in ``calibrate()`` (3 test
trials per pattern before any training, run lazily on first use), so
threat_value costs no simulation and is deterministic given the weights. Pass
``n_trials > 0`` to instead run fresh test trials and use their measured KC
spikes (ratio averaged over trials). Both are ~1.0 untrained and drop as the
pattern's synapses are depressed. ``mbon_spike_ratio`` gives the raw spike-level
measure (test-trial MBON spikes / calibration MBON spikes) for comparison only.

``weight_ratio(pattern)``: mean current/initial KC->MBON weight over synapses
from KCs recruited by that pattern (KCs that spiked in >= half of its
calibration trials).

``gate(pattern)`` = 1 + k * max(0, 1 - threat_value): a threshold multiplier >= 1
for ``run_reflex``.
"""
from __future__ import annotations

import numpy as np

from virtualdish.dish.dish import Dish, DishConfig
from virtualdish.tasks import base

STIM = dict(amp_mv=12.0, freq_hz=40.0, stim_ms=250, resp_ms=300, trial_ms=500,
            da_delay_ms=50, da_amount=1.0, pre_quiet_s=1.0, washout_s=1.25, unpaired_pre_s=1.0, unpaired_post_s=1.5)


class RoomMemory:
    def __init__(self, wiring: str = "flywire", condition: str = "plastic", seed: int = 0,
                 n_patterns: int = 6, model: str = "lif", k: float = 3.0,
                 k_per_pattern: int = 2, n_cal: int = 3, **stim):
        if wiring not in ("flywire", "shuffled", "random"):
            raise ValueError(f"unknown wiring {wiring!r}")
        if condition not in ("plastic", "plasticity_off", "unpaired"):
            raise ValueError(f"unknown condition {condition!r}")
        self.wiring, self.condition, self.seed = wiring, condition, seed
        self.n_patterns, self.k, self.n_cal = n_patterns, float(k), n_cal
        self.P = {**STIM, **stim}
        self.lr = 0.0 if condition == "plasticity_off" else 1.0

        cfg = DishConfig(seed=seed, wiring=wiring, wiring_seed=seed, dopamine=True,
                         **base.MODELS[model])
        cfg.bin_ms = 10.0
        self.dish = d = Dish(cfg).build()
        rng = np.random.default_rng(seed)
        sens = base.sensory_electrodes(d, n_patterns * k_per_pattern)
        if len(sens) < n_patterns * k_per_pattern:
            raise ValueError("not enough sensory electrodes for that many patterns")
        pick = rng.permutation(sens)
        self.electrodes = [np.sort(pick[i * k_per_pattern:(i + 1) * k_per_pattern])
                           for i in range(n_patterns)]
        self.kc = np.flatnonzero(d.roles == "KC")
        self.mbon = d.idx["MBON"]
        self.pre, self.post = d.edges("da")

        d.set_learning(da=0.0)
        d.run(1.0)                         # settle
        d.set_modulator_baseline()
        self.w_init = d.weights("da").copy()
        self.calibrated = False
        self.profile: dict[int, np.ndarray] = {}     # mean KC spike counts per pattern
        self.recruited: dict[int, np.ndarray] = {}   # bool mask over neurons
        self.mbon_base: dict[int, float] = {}
        self.n_trials = 0
        self.last: dict = {}

    # ------------------------------------------------------------------ trials
    def _trial(self, pattern: int, dopamine: bool, learn: bool) -> np.ndarray:
        """One 0.5 s trial. Returns per-neuron spike counts in the response window."""
        d, P = self.dish, self.P
        d.set_learning(da=self.lr if learn else 0.0)
        n0 = d._nspk.copy()
        d.mea_stim.train(self.electrodes[pattern], P["amp_mv"], P["freq_hz"], P["stim_ms"])
        if dopamine:
            d.run(P["da_delay_ms"] / 1000.0)
            d.dopamine(P["da_amount"])
            d.run((P["resp_ms"] - P["da_delay_ms"]) / 1000.0)
        else:
            d.run(P["resp_ms"] / 1000.0)
        counts = (d._nspk - n0).astype(float)
        d.run((P["trial_ms"] - P["resp_ms"]) / 1000.0)
        d.set_learning(da=0.0)
        self.n_trials += 1
        return counts

    def _drive(self, counts: np.ndarray, w: np.ndarray) -> float:
        return float(counts[self.pre] @ w)

    def calibrate(self) -> None:
        """Pre-training test trials (learning off): KC profile, recruited KCs,
        MBON spike baseline for every pattern."""
        if self.calibrated:
            return
        self.calibrated = True
        for p in range(self.n_patterns):
            C = np.array([self._trial(p, False, False) for _ in range(self.n_cal)])
            prof = np.zeros_like(C[0])
            prof[self.kc] = C[:, self.kc].mean(0)
            self.profile[p] = prof
            hits = np.zeros(len(prof), bool)
            hits[self.kc] = (C[:, self.kc] > 0).sum(0) >= max(1, int(np.ceil(self.n_cal / 2)))
            if not hits[self.pre].any():           # fallback: anatomy under the electrodes
                for e in self.electrodes[p]:
                    hits[self.dish.mea.neurons_under(int(e), 0.6)] = True
                hits &= np.isin(np.arange(len(hits)), self.kc)
            self.recruited[p] = hits
            self.mbon_base[p] = float(C[:, self.mbon].sum(1).mean())

    def present(self, pattern: int, outcome: str | None) -> float:
        """One trial. "safe" pairs dopamine with the stimulus, "threat" gives none,
        None is a test trial with learning off. Returns the MBON drive (KC spike
        counts x current KC->MBON weights, summed over synapses)."""
        if outcome not in ("safe", "threat", None):
            raise ValueError(f"outcome must be 'safe', 'threat' or None, got {outcome!r}")
        self.calibrate()
        if outcome is None:
            counts = self._trial(pattern, False, False)
        elif outcome == "safe" and self.condition == "unpaired":
            d = self.dish
            d.set_learning(da=self.lr)
            d.run(self.P["unpaired_pre_s"])
            d.dopamine(self.P["da_amount"])
            d.run(self.P["unpaired_post_s"])
            counts = self._trial(pattern, False, True)
        else:
            if outcome == "safe" and self.P["pre_quiet_s"] > 0:
                # quiet lead-in so the previous pattern's KC trace (tau 0.3 s)
                # has decayed (~1.3% left) when this trial's dopamine arrives
                self.dish.set_learning(da=self.lr)
                self.dish.run(self.P["pre_quiet_s"])
            counts = self._trial(pattern, outcome == "safe", True)
            if outcome == "safe" and self.P["washout_s"] > 0:
                # quiet washout so the port dopamine (tau_D 0.4 s) has decayed
                # (~1.4% left) before the next pattern arrives
                self.dish.set_learning(da=self.lr)
                self.dish.run(self.P["washout_s"])
                self.dish.set_learning(da=0.0)
        w = self.dish.weights("da")
        drive = self._drive(counts, w)
        self.last = dict(pattern=pattern, outcome=outcome, drive=drive,
                         drive_ratio=drive / max(self._drive(counts, self.w_init), 1e-12),
                         mbon_spikes=float(counts[self.mbon].sum()),
                         kc_spikes=float(counts[self.kc].sum()))
        return drive

    # ---------------------------------------------------------------- readouts
    def threat_value(self, pattern: int, n_trials: int = 0) -> float:
        """~1.0 untrained, lower = learned safe. n_trials=0 uses the calibrated KC
        profile (no simulation); n_trials>0 averages fresh test trials."""
        self.calibrate()
        w = self.dish.weights("da")
        if n_trials <= 0:
            prof = self.profile[pattern]
            return self._drive(prof, w) / max(self._drive(prof, self.w_init), 1e-12)
        vals = []
        for _ in range(n_trials):
            self.present(pattern, None)
            vals.append(self.last["drive_ratio"])
        return float(np.mean(vals))

    def gate(self, pattern: int) -> float:
        # Relative to the least-depressed pattern, so the small non-specific drop that
        # every stimulated pattern shows (~0.9) does not raise the threshold for threats.
        tvs = [self.threat_value(p) for p in range(self.n_patterns)]
        ref = max(max(tvs), 1e-9)
        return 1.0 + self.k * max(0.0, 1.0 - tvs[pattern] / ref)

    def weight_ratio(self, pattern: int) -> float:
        self.calibrate()
        m = self.recruited[pattern][self.pre]
        if not m.any():
            return float("nan")
        w = self.dish.weights("da")
        return float((w[m] / np.maximum(self.w_init[m], 1e-12)).mean())

    def mbon_spike_ratio(self, pattern: int, n_trials: int = 3) -> float:
        """Spike-level readout (diagnostic): test-trial MBON spikes / baseline."""
        self.calibrate()
        s = [self._trial(pattern, False, False)[self.mbon].sum() for _ in range(n_trials)]
        return float(np.mean(s) / max(self.mbon_base[pattern], 1e-9))

    def recruited_overlap(self) -> np.ndarray:
        """Jaccard overlap of recruited KC sets between patterns."""
        self.calibrate()
        n = self.n_patterns
        J = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = self.recruited[i], self.recruited[j]
                J[i, j] = J[j, i] = (a & b).sum() / max((a | b).sum(), 1)
        return J

    def weights(self) -> np.ndarray:
        return self.dish.weights("da")

    def sim_seconds(self) -> float:
        return self.dish.t
