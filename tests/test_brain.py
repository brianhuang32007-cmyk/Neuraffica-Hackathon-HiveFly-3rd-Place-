"""RoomMemory learns cue-specific safety only when dopamine plasticity is on."""
import numpy as np
import pytest

pytest.importorskip("virtualdish", reason="needs the private VirtualDish simulator")

from vdog.brain import RoomMemory

N_PAIRS = 20


def _train(condition):
    m = RoomMemory(wiring="flywire", condition=condition, seed=0)
    before = (m.threat_value(0), m.threat_value(1))
    for _ in range(N_PAIRS):
        m.present(0, "safe")
        m.present(1, "threat")
    return m, before


@pytest.fixture(scope="module")
def plastic():
    return _train("plastic")


@pytest.fixture(scope="module")
def frozen():
    return _train("plasticity_off")


def test_untrained_is_one(plastic):
    _, before = plastic
    assert before == pytest.approx((1.0, 1.0), abs=1e-6)


def test_plastic_learns_safe_pattern(plastic):
    m, _ = plastic
    tv0, tv1 = m.threat_value(0), m.threat_value(1)
    assert tv0 < tv1 - 0.1, (tv0, tv1)
    assert m.gate(0) > m.gate(1) >= 1.0
    assert m.weight_ratio(0) < m.weight_ratio(1) - 0.1
    # live test trials agree with the profile-based readout, and do not learn
    w = m.weights().copy()
    assert m.threat_value(0, n_trials=2) < m.threat_value(1, n_trials=2) - 0.1
    np.testing.assert_array_equal(w, m.weights())


def test_plasticity_off_stays_equal(frozen):
    m, _ = frozen
    tv0, tv1 = m.threat_value(0), m.threat_value(1)
    assert abs(tv0 - tv1) < 0.02 and abs(tv0 - 1.0) < 0.02, (tv0, tv1)
    assert m.gate(0) == pytest.approx(m.gate(1), abs=0.06)
