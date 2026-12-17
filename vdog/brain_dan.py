"""RoomMemoryDAN: reinforcement through the dish's own dopamine neurons, not the port.

Same trials, patterns, calibration and threat_value as ``vdog.brain.RoomMemory``
(this is a subclass; brain.py is not modified). Two things change:

1. "safe" dopamine. Instead of ``Dish.dopamine`` (a port that raises dopamine in
   every MBON regardless of wiring), a fixed subset of DAN neurons (the "safe
   channel", default the PAM12 + PAM13 + PAM14 cell types) is driven with
   direct depolarising kicks (``Dish.kick_neurons``, optogenetics-style), 30 kicks
   at 100 Hz. Their spikes reach MBONs only through the dish's own
   ``dopamine_release`` synapses (built in dish.py from the connectome's
   DAN->MBON edges, ``D_post += wd`` per spike, wd proportional to synapse
   count), so where the dopamine lands depends on the wiring under test
   (flywire / shuffled / random each have their own DAN->MBON edges). The DAN
   indices are the same neurons in every wiring (role order is identical).
   Implementation: the instance's ``dish.dopamine`` is replaced by a function
   that starts this burst, so the parent's trial timing (50 ms after onset;
   separate quiet window for "unpaired") is reused unchanged.

2. Readout. A fixed "device interface" defined from the INTACT flywire
   connectome: the MBONs that the safe-channel DANs innervate in flywire
   (>= ``min_target_syn`` DAN->MBON synapses). threat_value / present /
   weight_ratio only count KC->MBON synapses onto those MBONs, in every wiring.
   ``weight_ratio_all`` gives the parent's all-MBON measure for comparison.
"""
from __future__ import annotations

import numpy as np

from virtualdish.dish.dish import DishConfig, base_connectome

from .brain import RoomMemory

SAFE_CHANNEL = ("PAM12", "PAM13", "PAM14")


def flywire_channel(dan_types=SAFE_CHANNEL, min_target_syn: int = 10, seed: int = 0):
    """(DAN neuron indices, readout MBON indices) from the intact flywire graph."""
    c = base_connectome(DishConfig(seed=seed, wiring="flywire", dopamine=True))
    roles = c.neurons["role"].to_numpy()
    ct = c.neurons["cell_type"].astype(str).to_numpy()
    dans = np.flatnonzero((roles == "DAN") & np.isin(ct, list(dan_types)))
    e = np.flatnonzero(np.isin(c.pre, dans) & (roles[c.post] == "MBON"))
    tot = np.bincount(c.post[e], weights=c.n_syn[e], minlength=c.n)
    mbons = np.flatnonzero(tot >= min_target_syn)
    return dans, mbons


class RoomMemoryDAN(RoomMemory):
    def __init__(self, wiring="flywire", condition="plastic", seed=0, n_patterns=6, model="lif",
                 dan_types=SAFE_CHANNEL, min_target_syn=10, kick_mv=30.0, n_kicks=30,
                 kick_every_ms=10, **kw):
        super().__init__(wiring=wiring, condition=condition, seed=seed, n_patterns=n_patterns,
                         model=model, **kw)
        self.dan_idx, self.readout_mbons = flywire_channel(dan_types, min_target_syn, 0)
        d = self.dish
        assert np.all(d.roles[self.dan_idx] == "DAN") and np.all(d.roles[self.readout_mbons] == "MBON")
        self.readout_syn = np.isin(self.post, self.readout_mbons)
        self.kick_mv, self.n_kicks = float(kick_mv), int(n_kicks)
        self._kicks_left = 0
        self.dan_bursts = 0

        def kick(dish):
            if self._kicks_left > 0:
                dish.kick_neurons(self.dan_idx, self.kick_mv)
                self._kicks_left -= 1

        d.add_controller(kick, every_ms=kick_every_ms)
        d.dopamine = self._dan_burst          # parent's d.dopamine(...) calls land here

    def _dan_burst(self, amount: float = 1.0, mbon_mask=None) -> None:
        self._kicks_left = self.n_kicks
        self.dan_bursts += 1

    # readout restricted to the fixed flywire-defined MBONs
    def _drive(self, counts: np.ndarray, w: np.ndarray) -> float:
        m = self.readout_syn
        return float(counts[self.pre[m]] @ w[m])

    def weight_ratio(self, pattern: int) -> float:
        self.calibrate()
        m = self.recruited[pattern][self.pre] & self.readout_syn
        if not m.any():
            return float("nan")
        w = self.dish.weights("da")
        return float((w[m] / np.maximum(self.w_init[m], 1e-12)).mean())

    def weight_ratio_all(self, pattern: int) -> float:
        return RoomMemory.weight_ratio(self, pattern)

    def readout_synapses(self, pattern: int) -> int:
        self.calibrate()
        return int((self.recruited[pattern][self.pre] & self.readout_syn).sum())
