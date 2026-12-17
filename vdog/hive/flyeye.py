"""Fly eye front end: the camera image drives the fly's LC10a visual neurons directly.

The kit's PursuitCircuit normally receives one number (a target bearing) and turns it into a
Gaussian bump of input over its 234 LC10a neurons. Here the picture itself is projected onto
the LC10a retinotopic map from the FlyWire pack: each LC10a neuron is driven by how much of the
target colour falls inside its own receptive field (azimuth from the connectome's eye-column
map, width SIGMA_RF = 10 deg as in the kit). The rest is the connectome:
LC10a -> AOTU019 / AOTU025 (+ bridging types) -> DNa02 left minus right = turn command.
No bearing is computed outside the circuit.
"""
from __future__ import annotations

import math

import numpy as np

from . import detect as D


def retina_profiles(frame, cfg, fov_deg: float = 60.0, n_bins: int = 64) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per landmark kind: (azimuth_rad of each bin, + = left; saliency 0..1 per bin)."""
    if frame is None:
        return {}
    out = {}
    w = frame.shape[1]
    edges = np.linspace(0, w, n_bins + 1).astype(int)
    centres = (edges[:-1] + edges[1:]) / 2.0
    az = np.radians((0.5 - centres / w) * fov_deg)
    for kind, m in D.masks(frame, cfg).items():
        col = (m > 0).mean(axis=0)  # share of each pixel column that is target-coloured
        sal = np.array([col[a:b].mean() if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:])])
        peak = sal.max()
        out[kind] = (az, sal / peak if peak > 0.02 else np.zeros_like(sal))
    return out


def lc10a_drive(circuit, az: np.ndarray, sal: np.ndarray, mirror: bool = False) -> np.ndarray:
    """External input to every unit: each LC10a gets the saliency inside its receptive field."""
    from flybrain_models.pursuit import LC10A_INPUT, SIGMA_RF

    ext = circuit._bias.copy()
    a = -az if mirror else az
    d = (circuit._rf[:, None] - a[None, :] + math.pi) % (2 * math.pi) - math.pi
    rf = np.exp(-0.5 * (d / SIGMA_RF) ** 2)  # (n_lc10a, n_bins)
    ext[circuit._lc_in] += LC10A_INPUT * (rf * sal[None, :]).max(axis=1)
    return ext


def step_retina(circuit, profile, dt: float):
    """Advance the pursuit circuit with image-driven LC10a input; returns its PursuitOutput."""
    az, sal = profile
    circuit._advance(circuit.r, lc10a_drive(circuit, az, sal), dt)
    if circuit.mirror_average:
        circuit._advance(circuit.r_mirror, lc10a_drive(circuit, az, sal, mirror=True), dt)
    return circuit.output()


def is_fly_circuit(p) -> bool:
    return all(hasattr(p, k) for k in ("_lc_in", "_rf", "_bias", "_advance", "r"))
