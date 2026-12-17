"""Dead-reckoning pose for one dog: heading from the fly compass, position from the gait.

Heading: the IMU's fused yaw is turned into an angular velocity plus a cue exactly like
fly-compass's loop does (finite difference of consecutive samples, a slow pull of the integral
back onto the measured yaw, and the yaw itself as the landmark cue on ticks with a fresh sample).
That (omega, dt, cue) drives the connectome ring attractor (``flybrain_models.compass``) and the
gyro integrator baseline side by side; the driving model (``--brain``) gives the heading used for
the pose, the other is logged next to it.

Position: forward speed of the gait that is actually running (table below, overridable by
``room/gaits.json``) along the current heading. ASSUMED speeds for a Bittle X on a hard floor,
not measured: calibrate by timing a 2 m walk and write the numbers into ``room/gaits.json``
(``{"wkF": {"v": 0.11, "w": 0}, ...}``; v in m/s, w in deg/s, + = left/counter-clockwise).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

# gait -> (forward m/s, turn deg/s, + = left). ASSUMED.
DEFAULT_GAITS: dict[str, tuple[float, float]] = {
    "up": (0.0, 0.0),
    "rest": (0.0, 0.0),
    "wkF": (0.10, 0.0),
    "crF": (0.05, 0.0),
    "wkL": (0.08, 25.0),
    "wkR": (0.08, -25.0),
    "vtL": (0.0, 45.0),
    "vtR": (0.0, -45.0),
    "bkF": (-0.06, 0.0),
    "bk": (-0.06, 0.0),
}


def wrap_deg(a: float) -> float:
    a = math.fmod(a + 180.0, 360.0)
    if a <= 0:
        a += 360.0
    return a - 180.0


def load_gaits(path: str | None = "room/gaits.json") -> dict[str, tuple[float, float]]:
    g = dict(DEFAULT_GAITS)
    if path and os.path.exists(path):
        try:
            with open(path) as f:
                d = json.load(f)
            for k, v in d.items():
                if isinstance(v, dict):
                    g[k] = (float(v.get("v", g.get(k, (0, 0))[0])), float(v.get("w", g.get(k, (0, 0))[1])))
                else:
                    g[k] = (float(v[0]), float(v[1]))
        except Exception as e:  # noqa: BLE001
            print(f"odometry: ignoring {path}: {e}", flush=True)
    return g


class HeadingEstimator:
    """IMU yaw samples -> heading from the compass ring(s) and the gyro integrator.

    All headings are in the room frame: ``start_heading_deg`` + the turn since the first sample.
    ``brain``: connectome | rewired | baseline (which model drives ``heading_deg``)."""

    def __init__(self, start_heading_deg: float, brain: str = "connectome", tau_correct_s: float = 0.5,
                 cue: bool = True, seed: int = 0):
        self.start = float(start_heading_deg)
        self.brain = brain
        self.tau = tau_correct_s
        self.cue = cue
        self.models: dict = {}
        try:
            from flybrain_models.compass import GyroIntegrator, RingAttractor

            self.models["gyro"] = GyroIntegrator()
            if brain in ("connectome", "rewired"):
                self.models["ring"] = RingAttractor.from_pack("central_complex", variant=brain, seed=seed)
        except Exception as e:  # noqa: BLE001 - fall back to plain integration
            print(f"odometry: compass models unavailable ({e}); integrating yaw", flush=True)
        for m in self.models.values():
            m.reset(0.0)
        self.yaw0: float | None = None
        self.last_yaw_unwrapped: float | None = None
        self.last_sample_t: float | None = None
        self.omega = 0.0  # rad/s, piecewise constant between samples
        self.integral = 0.0  # rad, integral of omega (relative frame)
        self.truth_rel = 0.0  # rad, unwrapped measured yaw relative to the first sample
        self.heading_deg = self.start
        self.heading_gyro_deg = self.start
        self.heading_imu_deg = self.start
        self.conf = None

    def update(self, sample, dt: float) -> float:
        """``sample``: a fresh ImuSample-like (``.t``, ``.yaw_deg``) or None. Returns heading_deg."""
        cue = None
        if sample is not None and sample.t != self.last_sample_t:
            y = float(sample.yaw_deg)
            if self.yaw0 is None:
                self.yaw0, self.last_yaw_unwrapped = y, 0.0
                self.last_sample_t = sample.t
            else:
                prev = self.last_yaw_unwrapped
                rel = prev + wrap_deg((y - self.yaw0) - prev)
                span = max(0.04, sample.t - self.last_sample_t)
                self.omega = math.radians(rel - prev) / span
                self.last_yaw_unwrapped = rel
                self.last_sample_t = sample.t
            self.truth_rel = math.radians(self.last_yaw_unwrapped)
            if self.cue:
                cue = self.truth_rel
        # omega + slow correction toward the measured yaw (fly-compass loop.py)
        w = self.omega + (self.truth_rel - self.integral) / self.tau if self.tau > 0 else self.omega
        w = max(-12.0, min(12.0, w))
        self.integral += w * dt
        out = {}
        for k, m in self.models.items():
            out[k] = m.step(w, dt, cue_rad=cue)
        self.heading_imu_deg = wrap_deg(self.start + math.degrees(self.truth_rel))
        g = out.get("gyro", self.integral)
        self.heading_gyro_deg = wrap_deg(self.start + math.degrees(g))
        main = out.get("ring") if self.brain != "baseline" else None
        if main is None:
            main = g
        else:
            self.conf = getattr(self.models["ring"], "confidence", None)
        self.heading_deg = wrap_deg(self.start + math.degrees(main))
        return self.heading_deg


@dataclass
class Odometry:
    x: float
    y: float
    heading_deg: float
    gaits: dict | None = None
    width_m: float = 8.0
    depth_m: float = 6.0
    distance_m: float = 0.0

    def __post_init__(self):
        if self.gaits is None:
            self.gaits = dict(DEFAULT_GAITS)

    def step(self, gait: str, dt: float, heading_deg: float | None = None) -> tuple[float, float, float]:
        """Advance by dt with ``gait`` running. ``heading_deg`` from the compass if available,
        otherwise the gait's turn rate is integrated."""
        v, w = self.gaits.get(gait, (0.0, 0.0))
        if heading_deg is None:
            self.heading_deg = wrap_deg(self.heading_deg + w * dt)
        else:
            self.heading_deg = wrap_deg(heading_deg)
        h = math.radians(self.heading_deg)
        self.x += v * dt * math.cos(h)
        self.y += v * dt * math.sin(h)
        self.distance_m += abs(v * dt)
        # the dog cannot leave the room
        self.x = min(max(self.x, 0.05), self.width_m - 0.05)
        self.y = min(max(self.y, 0.05), self.depth_m - 0.05)
        return self.x, self.y, self.heading_deg

    def nudge(self, metres: float) -> None:
        """Carry mode: the operator says the dog was moved ``metres`` along its heading."""
        h = math.radians(self.heading_deg)
        self.x += metres * math.cos(h)
        self.y += metres * math.sin(h)
        self.x = min(max(self.x, 0.05), self.width_m - 0.05)
        self.y = min(max(self.y, 0.05), self.depth_m - 0.05)
