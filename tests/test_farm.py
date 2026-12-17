import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))  # so `fakes` resolves here and in spawned workers

import fakes  # noqa: E402

from vdog import analysis, farm  # noqa: E402
from vdog.baselines import NoMemory, TableMemory  # noqa: E402

DEPS = "fakes"
SMALL = {"n_train": 20, "n_test": 40, "eval_every": 5}


def test_table_memory():
    m = TableMemory(6, k=3.0)
    assert m.threat_value(0) == 1.0 and m.gate(0) == 1.0
    m.present(0, "safe")
    m.present(0, "safe")
    assert math.isclose(m.threat_value(0), 1 / 3)
    assert m.gate(0) > 1.0
    m.present(1, "threat")
    assert m.threat_value(1) == 1.0
    m.present(2, None)
    assert m.threat_value(2) == 1.0
    assert NoMemory(6).gate(3) == 1.0 and m.sim_seconds() == 0.0


def test_run_one_keys():
    for mem in ("virtualdish", "table", "none"):
        r = farm.run_one({"memory": mem, "seed": 1, **SMALL}, deps=DEPS)
        assert "error" not in r, r.get("error")
        for k in ("cfg", "group", "curve", "threat_value", "gate", "wall_seconds", "sim_seconds"):
            assert k in r
        for ph in ("before", "after"):
            for m in ("catch_rate", "false_alarms_per_min", "reaction_ms"):
                assert f"{ph}_{m}" in r
        assert [p["n_train"] for p in r["curve"]] == [0, 5, 10, 15, 20]
        json.dumps(r)
    vd = farm.run_one({"memory": "virtualdish", "seed": 1, **SMALL}, deps=DEPS)
    assert vd["after_false_alarms_per_min"] < vd["before_false_alarms_per_min"]
    assert vd["sim_seconds"] == 20.0
    none = farm.run_one({"memory": "none", "seed": 1, **SMALL}, deps=DEPS)
    assert none["after_false_alarms_per_min"] == none["before_false_alarms_per_min"]


def test_run_one_error_is_caught():
    r = farm.run_one({"memory": "table", **SMALL}, deps={**fakes.get_deps(), "Room": fakes.BrokenRoom})
    assert "error" in r and "boom" in r["error"]


def test_default_grid():
    g = farm.default_grid(range(2))
    assert len(g) == 2 * 15
    assert len({farm.cfg_key(c) for c in g}) == len(g)


def test_sweep_resume(tmp_path):
    out = tmp_path / "sweep.jsonl"
    grid = [{**c, **SMALL} for c in farm.default_grid(range(2))][:8]
    assert farm.sweep(grid, workers=2, out=str(out), deps=DEPS) == 8
    lines = out.read_text().splitlines()
    assert len(lines) == 8
    assert all("error" not in json.loads(line) for line in lines)
    bigger = grid + [{**c, **SMALL} for c in farm.default_grid(range(2, 3))][:2]
    assert farm.sweep(bigger, workers=2, out=str(out), deps=DEPS) == 2
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 10
    assert len({farm.cfg_key(r["cfg"]) for r in rows}) == 10


def test_analysis(tmp_path):
    out = tmp_path / "sweep.jsonl"
    grid = [{**c, **SMALL} for c in farm.default_grid(range(4))]
    with open(out, "w") as fh:
        for cfg in grid:
            fh.write(json.dumps(farm.run_one(cfg, deps=DEPS)) + "\n")
        fh.write(json.dumps({"cfg": {"seed": 99}, "error": "Traceback: fake"}) + "\n")
    summary = analysis.analyse([str(out)], tmp_path / "res")
    assert len(summary) == 15
    for f in ("table.md", "table.csv", "learning_curves.png", "bars.png"):
        p = tmp_path / "res" / f
        assert p.exists() and p.stat().st_size > 0, f
    md = (tmp_path / "res" / "table.md").read_text()
    assert "fly + VD[flywire,plastic]" in md and "1 run(s) failed" in md
