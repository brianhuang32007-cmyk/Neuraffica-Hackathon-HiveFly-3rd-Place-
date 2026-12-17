"""RoomMemoryDAN: safe-channel DAN stimulation (flywire) learns the paired pattern
at the fixed flywire readout; plasticity_off does not."""
import pytest

pytest.importorskip("virtualdish", reason="needs the private VirtualDish simulator")

from vdog.brain_dan import RoomMemoryDAN


def _train(condition):
    m = RoomMemoryDAN(wiring="flywire", condition=condition, seed=0)
    for _ in range(20):
        m.present(0, "safe")
        m.present(1, "threat")
    return m


@pytest.fixture(scope="module")
def plastic():
    return _train("plastic")


def test_channel_anatomy(plastic):
    assert len(plastic.dan_idx) > 20 and 0 < len(plastic.readout_mbons) < 20
    assert plastic.dan_bursts == 20
    assert plastic.readout_synapses(0) > 20 and plastic.readout_synapses(1) > 20


def test_flywire_learns_paired_pattern(plastic):
    tv0, tv1 = plastic.threat_value(0), plastic.threat_value(1)
    assert tv0 < tv1 - 0.03, (tv0, tv1)
    assert plastic.gate(0) > plastic.gate(1)


def test_plasticity_off_stays_equal():
    m = _train("plasticity_off")
    assert abs(m.threat_value(0) - 1.0) < 0.01 and abs(m.threat_value(1) - 1.0) < 0.01
