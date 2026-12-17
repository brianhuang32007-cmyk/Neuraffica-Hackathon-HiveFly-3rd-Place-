"""Hive synapse sharing: export/import round-trip, merge idempotence, frozen hook."""
import json
import os
import time

import numpy as np
import pytest

from vdog.hive import synapse_share as ss
from vdog.hive.memory_hook import SharedMushroomMemory, frozen_delta_path


@pytest.fixture(scope="module")
def pair():
    pytest.importorskip("virtualdish", reason="needs the private VirtualDish simulator")
    a = ss.make_brain("flywire", noise_seed=1001, graph_seed=1, pattern_seed=1)
    b = ss.make_brain("flywire", noise_seed=2001, graph_seed=1, pattern_seed=1)
    for _ in range(2):                       # a little real learning on A
        a.present(0, "safe")
        a.present(1, "threat")
    return a, b


def test_same_graph_different_noise_identical_synapses(pair):
    a, b = pair
    assert a.dish.cfg.seed != b.dish.cfg.seed
    assert np.array_equal(a.pre, b.pre) and np.array_equal(a.post, b.post)
    assert np.array_equal(a.w_init, b.w_init)
    assert all(np.array_equal(x, y) for x, y in zip(a.electrodes, b.electrodes))


def test_roundtrip_reproduces_weights(pair):
    a, b = pair
    d = ss.export_delta(a, label="exit")
    assert d["n_syn"] == len(a.w_init) and 0 < len(d["idx"]) < d["n_syn"]
    d = json.loads(json.dumps(d))            # over the wire
    size = ss.delta_size(d)
    assert size["json_bytes"] < 40 * size["n_changed"] + 400
    ss.import_delta(b, d, "replace")
    wa, wb = a.dish.weights("da"), b.dish.weights("da")
    assert np.allclose(wb, wa, rtol=1e-6, atol=1e-12)
    # threat_value uses each brain's own calibrated KC profile (different noise): close, not equal
    assert abs(b.threat_value(0) - a.threat_value(0)) < 0.02
    assert a.threat_value(0) < 1.0
    ss.reset_weights(b)
    assert np.array_equal(b.dish.weights("da"), b.w_init)


def test_merge_idempotent_and_minimum(pair):
    a, b = pair
    dA = ss.export_delta(a)
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(a.w_init), 500, replace=False))
    dC = {"idx": idx.tolist(), "dw": (-rng.uniform(0, 0.3, 500)).tolist(),
          "n_syn": len(a.w_init), "wiring": "flywire"}
    ss.reset_weights(b)
    ss.import_delta(b, dA, "merge")
    ss.import_delta(b, dC, "merge")
    w1 = b.dish.weights("da").copy()
    ss.import_delta(b, dC, "merge")
    ss.import_delta(b, dA, "merge")
    assert np.array_equal(b.dish.weights("da"), w1)
    expect = b.w_init * np.minimum(ss.delta_rel(dA), ss.delta_rel(dC))
    assert np.allclose(w1, expect, rtol=1e-9)
    ss.reset_weights(b)


@pytest.mark.skipif(not os.path.exists("results/hive/share/frozen_profiles.json"),
                    reason="run scripts/share_demo.py --profiles first")
def test_frozen_hook_no_brian2(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("Brian2 used by frozen backend")
    monkeypatch.setattr(ss, "make_brain", boom)
    try:  # with the simulator installed, also prove it is never started
        from virtualdish.dish.dish import Dish
        import vdog.brain_dan
    except ImportError:
        pass
    else:
        monkeypatch.setattr(Dish, "run", boom)
        monkeypatch.setattr(Dish, "build", boom)
        monkeypatch.setattr(vdog.brain_dan.RoomMemoryDAN, "__init__", boom)

    t0 = time.time()
    B = SharedMushroomMemory("frozen", wiring="flywire", seed=10, dog="B")
    v0 = B.on_landmark("exit", 0.9)
    assert v0 == pytest.approx(1.0)
    assert B.summary()["source"] == "replayed-from-simulation"
    dA = json.load(open(frozen_delta_path("flywire", 10, "A_exit")))
    assert B.import_delta(dA)
    v1 = B.on_landmark("exit", 0.9)
    assert v1 < 1.0
    assert B.import_delta(dA)                # merge idempotent in the hook too
    assert B.on_landmark("exit", 0.9) == pytest.approx(v1)
    A = SharedMushroomMemory("frozen", wiring="flywire", seed=10, dog="A",
                             delta_file=frozen_delta_path("flywire", 10, "A_exit"))
    assert A.export_delta()["replayed_from_simulation"] is True
    assert A.on_landmark("exit", 1.0) == pytest.approx(v1)
    assert time.time() - t0 < 2.0
