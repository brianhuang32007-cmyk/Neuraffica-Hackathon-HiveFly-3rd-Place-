import numpy as np

from vdog.episodes import N_PATTERNS, classifier_accuracy, pattern_features
from vdog.reflex import evaluate, make_reflex, run_reflex
from vdog.room import Room, render_room


def _sig(eps):
    return [(e.pattern, e.threat, e.ep.raw_l.tobytes(), e.ep.raw_r.tobytes()) for e in eps]


def test_determinism_by_seed():
    a = Room(3).sample(20, np.random.default_rng(1))
    b = Room(3).sample(20, np.random.default_rng(1))
    assert _sig(a) == _sig(b)
    r0, r1 = Room(0), Room(1)
    assert r0.harmless == Room(0).harmless and np.allclose(r0.freq, Room(0).freq)
    rooms = [Room(s) for s in range(8)]
    assert len({(tuple(r.patterns), tuple(np.round(r.freq, 6))) for r in rooms}) > 1
    for r in rooms:
        assert r.harmless and len(r.patterns) > len(r.harmless)  # >= 1 threat, >= 1 harmless
        assert abs(r.freq.sum() - 1) < 1e-9
    m = make_reflex("fly")
    assert run_reflex(m, a[0]) == run_reflex(m, a[0])
    assert pattern_features(a[0]).shape == (6,)


def test_gate_restores_threshold():
    m = make_reflex("fly")
    th = m.gf_thresholds
    rep = Room(0).sample(1, np.random.default_rng(0))[0]
    run_reflex(m, rep, gate=3.0)
    assert m.gf_thresholds == th
    d = make_reflex("distance")
    t0 = d._trigger.threshold
    run_reflex(d, rep, gate=2.0)
    assert d._trigger.threshold == t0


def test_oracle_gate_cuts_false_alarms_not_catches():
    room = Room(0)
    eps = room.sample(80, np.random.default_rng(7))
    m = make_reflex("fly")
    base = evaluate(m, eps)
    orac = evaluate(m, eps, room.oracle_gates())
    assert base["false_alarms_per_min"] > 0
    assert orac["false_alarms_per_min"] < base["false_alarms_per_min"]
    assert orac["catch_rate"] >= base["catch_rate"]


def test_classifier_accuracy():
    assert classifier_accuracy(n_per=30, seed=321) > 0.9


def test_render(tmp_path):
    room = Room.from_rectangle(8, 6, boxes=[(1, 4, 3, 5)], seed=2)
    assert room.layout["width_m"] == 8 and N_PATTERNS == 6
    out = render_room(room, str(tmp_path / "room.png"))
    assert (tmp_path / "room.png").stat().st_size > 1000 and out
