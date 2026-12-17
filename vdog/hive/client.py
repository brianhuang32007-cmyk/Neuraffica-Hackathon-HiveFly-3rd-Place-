"""HiveClient: tiny, control-loop-safe client for the Hive server.

Every call uses a short timeout (0.3 s default) and swallows errors (logged once until the
Hive answers again), returning None on failure. Never raises into the caller.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Optional, Sequence

import requests

log = logging.getLogger("vdog.hive.client")


def _f(v):
    """numpy scalars / None -> plain JSON values."""
    if v is None:
        return None
    try:
        return float(v)
    except Exception:
        return v


class HiveClient:
    def __init__(self, url: str = "http://127.0.0.1:8800", dog: str = "A", timeout: float = 0.3):
        self.url = url.rstrip("/")
        self.dog = str(dog)
        self.timeout = timeout
        self.since = 0           # last synapse seq pulled
        self._down = False       # currently failing (already logged)
        self._s = requests.Session()

    # -- plumbing
    def _req(self, method: str, path: str, **kw) -> Optional[Any]:
        try:
            r = self._s.request(method, self.url + path, timeout=self.timeout, **kw)
            r.raise_for_status()
            if self._down:
                log.warning("hive reachable again at %s", self.url)
                self._down = False
            return r.json()
        except Exception as e:  # noqa: BLE001 - must never raise into the control loop
            if not self._down:
                log.warning("hive unreachable (%s %s): %s; continuing without it", method, path, e)
                self._down = True
            return None

    @property
    def ok(self) -> bool:
        return not self._down

    # -- API
    def pose(self, x, y, heading_deg, heading_gyro_deg=None, gait=None, battery_v=None, t=None, role=None):
        body = {"dog": self.dog, "t": t or time.time(), "x": _f(x), "y": _f(y),
                "heading_deg": _f(heading_deg), "heading_gyro_deg": _f(heading_gyro_deg),
                "gait": gait, "battery_v": _f(battery_v)}
        if role:
            body["role"] = str(role)
        return self._req("POST", "/pose", json=body)

    def sighting(self, kind, x, y, confidence=0.5, bearing_deg=None, range_m=None, t=None):
        return self._req("POST", "/sighting", json={
            "dog": self.dog, "t": t or time.time(), "kind": str(kind), "x": _f(x), "y": _f(y),
            "bearing_deg": _f(bearing_deg), "range_m": _f(range_m), "confidence": _f(confidence)})

    def push_synapses(self, label, pattern=None, idx: Sequence[int] = (), dw: Sequence[float] = (),
                      wiring="flywire", meta=None, delta=None, t=None):
        """Push a learned weight change. Pass either idx+dw or a ready delta dict."""
        if delta is None:
            delta = {"idx": [int(i) for i in idx], "dw": [float(w) for w in dw]}
        else:
            delta = {"idx": [int(i) for i in delta.get("idx", [])],
                     "dw": [float(w) for w in delta.get("dw", [])]}
        return self._req("POST", "/synapses", json={
            "dog": self.dog, "t": t or time.time(), "label": str(label),
            "pattern": None if pattern is None else int(pattern), "delta": delta,
            "wiring": wiring, "meta": meta or {}})

    def pull_synapses(self) -> list:
        """Other dogs' deltas since the last pull ([] on failure)."""
        r = self._req("GET", "/synapses", params={"since": self.since, "not_from": self.dog})
        if not r:
            return []
        items = r.get("items", [])
        if items:
            self.since = max(self.since, max(int(i["seq"]) for i in items))
        else:
            self.since = max(self.since, int(r.get("seq", self.since)))
        return items

    def state(self):
        return self._req("GET", "/state")

    def route(self, x, y):
        return self._req("GET", "/route", params={"x": _f(x), "y": _f(y)})

    def reset(self):
        return self._req("POST", "/reset")

    # -- swarm
    def visit(self, landmark_id, t=None):
        return self._req("POST", "/visit", json={"dog": self.dog, "landmark_id": str(landmark_id),
                                                 "t": t or time.time()})

    def post_frame(self, jpeg: bytes):
        """Post this dog's latest camera picture (raw JPEG bytes)."""
        if not jpeg:
            return None
        return self._req("POST", "/frame", params={"dog": self.dog}, data=bytes(jpeg),
                         headers={"Content-Type": "image/jpeg"})

    def assign(self, kind=None):
        """Next target for this dog: {"kind","landmark","goal","path"} (None on failure)."""
        params = {"dog": self.dog}
        if kind:
            params["kind"] = kind
        return self._req("GET", "/assign", params=params)
