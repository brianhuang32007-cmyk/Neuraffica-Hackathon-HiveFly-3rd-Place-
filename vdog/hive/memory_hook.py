"""SharedMushroomMemory: the hook the robot node calls on every landmark sighting.

    mem = SharedMushroomMemory(backend="frozen" | "live", wiring="flywire", seed=10)
    v = mem.on_landmark("exit", confidence)   # -> threat_value-like float, lower = learned
    d = mem.export_delta()                    # dict for POST /synapses (idx, dw, ...)
    mem.import_delta(d)                       # another dog's delta (merge by default)
    mem.summary()                             # dict for the UI / logs

Backends
- "live": a RoomMemoryDAN (Brian2) runs in a background thread. on_landmark only
  queues the event and returns the latest cached value at once; the worker runs
  the trial ("exit"/"extinguisher" sightings with confidence >= learn_conf are
  paired with safe-channel dopamine, others are test trials) and refreshes the
  cached values. The live loop is never blocked by Brian2 (~2 s per event).
- "frozen": no simulation. Loads a precomputed delta written by
  scripts/share_demo.py (results/hive/share/deltas/*.json). Values are computed
  from the delta's relative weights over the synapses each landmark's recruited
  KCs make onto the readout MBONs, stored with the delta in
  results/hive/share/frozen_profiles.json. ``summary()["source"]`` says
  "replayed-from-simulation" so a demo never presents this as live learning.
"""
from __future__ import annotations

import glob
import json
import os
import queue
import threading
import time

import numpy as np

from .synapse_share import LANDMARKS, delta_rel

SHARE_DIR = "results/hive/share"


class SharedMushroomMemory:
    def __init__(self, backend: str = "frozen", wiring: str = "flywire", seed: int = 10,
                 dog: str = "A", noise_seed: int | None = None, learn_conf: float = 0.6,
                 delta_file: str | None = None, share_dir: str = SHARE_DIR):
        if backend not in ("live", "frozen"):
            raise ValueError("backend must be 'live' or 'frozen'")
        self.backend, self.wiring, self.seed, self.dog = backend, wiring, int(seed), dog
        self.learn_conf = float(learn_conf)
        self.share_dir = share_dir
        self.values = {k: 1.0 for k in LANDMARKS}
        self.n_events = 0
        self.n_learned = 0
        self.n_imports = 0
        self.import_log: list[dict] = []
        self._lock = threading.Lock()
        if backend == "frozen":
            self._init_frozen(delta_file)
        else:
            self._q: queue.Queue = queue.Queue(maxsize=64)
            self._mem = None
            self._ready = threading.Event()
            ns = noise_seed if noise_seed is not None else (1000 if dog == "A" else 2000) + self.seed
            self._th = threading.Thread(target=self._worker, args=(ns,), daemon=True)
            self._th.start()

    # ---------------------------------------------------------------- frozen
    def _init_frozen(self, delta_file):
        prof_path = os.path.join(self.share_dir, "frozen_profiles.json")
        with open(prof_path) as f:
            P = json.load(f)
        key = f"{self.wiring}_s{self.seed}"
        if key not in P:
            raise FileNotFoundError(f"no frozen profile for {key} in {prof_path}")
        self._prof = {k: (np.asarray(v["syn"], int), np.asarray(v["w"], float))
                      for k, v in P[key]["landmarks"].items()}
        self._n_syn = int(P[key]["n_syn"])
        self._rel = np.ones(self._n_syn)
        self.frozen_source = None
        if delta_file:
            with open(delta_file) as f:
                self._replayed = json.load(f)
            self.frozen_source = delta_file
        else:
            self._replayed = None
        self._own_delta = self._replayed     # what this dog "learned" (replayed)
        if self._replayed is not None:
            self._rel = delta_rel(self._replayed)
        self._refresh_frozen()

    def _refresh_frozen(self):
        for k, (syn, w) in self._prof.items():
            self.values[k] = float((w * self._rel[syn]).sum() / max(w.sum(), 1e-12))

    # ------------------------------------------------------------------ live
    def _worker(self, noise_seed):
        from .synapse_share import make_brain
        self._mem = make_brain(self.wiring, noise_seed=noise_seed, graph_seed=self.seed,
                               pattern_seed=self.seed)
        self._mem.calibrate()
        self._refresh_live()
        self._ready.set()
        while True:
            item = self._q.get()
            if item is None:
                return
            op, arg = item
            try:
                if op == "event":
                    kind, conf = arg
                    p = LANDMARKS[kind]
                    learn = kind in ("exit", "extinguisher") and conf >= self.learn_conf
                    self._mem.present(p, "safe" if learn else None)
                    self.n_learned += int(learn)
                elif op == "import":
                    from .synapse_share import import_delta
                    delta, mode = arg
                    import_delta(self._mem, delta, mode)
                self._refresh_live()
            except Exception as e:          # never kill the worker
                self.import_log.append({"error": repr(e), "t": time.time()})
            finally:
                self._q.task_done()

    def _refresh_live(self):
        v = {k: self._mem.threat_value(p) for k, p in LANDMARKS.items()}
        with self._lock:
            self.values.update(v)

    def wait_idle(self, timeout: float = 120.0) -> bool:
        """Live backend: block until queued events are processed (tests/demos only)."""
        if self.backend != "live":
            return True
        if not self._ready.wait(timeout):
            return False
        t0 = time.time()
        while self._q.unfinished_tasks and time.time() - t0 < timeout:
            time.sleep(0.05)
        return not self._q.unfinished_tasks

    def close(self):
        if self.backend == "live":
            self._q.put(None)

    # ------------------------------------------------------------- interface
    def on_landmark(self, kind: str, confidence: float = 1.0) -> float:
        """Record a sighting; return the current value for that landmark (no blocking)."""
        if kind not in LANDMARKS:
            return 1.0
        self.n_events += 1
        if self.backend == "live":
            try:
                self._q.put_nowait(("event", (kind, float(confidence))))
            except queue.Full:
                pass
        with self._lock:
            return float(self.values[kind])

    def export_delta(self) -> dict | None:
        if self.backend == "live":
            if self._mem is None:
                return None
            from .synapse_share import export_delta
            return export_delta(self._mem)
        if self._own_delta is None:
            return None
        d = dict(self._own_delta)
        d["replayed_from_simulation"] = True
        return d

    def import_delta(self, d: dict, mode: str = "merge") -> bool:
        if not d or "idx" not in d:
            return False
        self.n_imports += 1
        self.import_log.append({"t": time.time(), "n": len(d["idx"]), "label": d.get("label"),
                                "mode": mode})
        if self.backend == "live":
            try:
                self._q.put_nowait(("import", (d, mode)))
            except queue.Full:
                return False
            return True
        if int(d.get("n_syn", -1)) != self._n_syn:
            return False
        r = delta_rel(d)
        self._rel = r if mode == "replace" else np.minimum(self._rel, r)
        self._refresh_frozen()
        return True

    def summary(self) -> dict:
        with self._lock:
            vals = dict(self.values)
        s = {"dog": self.dog, "backend": self.backend, "wiring": self.wiring, "seed": self.seed,
             "values": vals, "n_events": self.n_events, "n_learned": self.n_learned,
             "n_imports": self.n_imports}
        if self.backend == "frozen":
            s["source"] = "replayed-from-simulation"
            s["note"] = ("values computed from a precomputed VirtualDish weight delta "
                         "(scripts/share_demo.py), not live learning on this robot")
            s["delta_file"] = self.frozen_source
        else:
            s["source"] = "live-brian2"
            s["ready"] = self._ready.is_set()
            s["queued"] = self._q.qsize()
        return s


def frozen_delta_path(wiring="flywire", seed=10, who="A_exit", share_dir=SHARE_DIR) -> str:
    p = os.path.join(share_dir, "deltas", f"{wiring}_s{seed}_{who}.json")
    if not os.path.exists(p):
        alts = sorted(glob.glob(os.path.join(share_dir, "deltas", f"{wiring}_s*_{who}.json")))
        if not alts:
            raise FileNotFoundError(p)
        p = alts[0]
    return p
