import json
import re

import numpy as np

from vdog.reflex import make_reflex, run_reflex
from vdog.room import Room
from vdog.studio import build as sb
from vdog.studio.sim import D_CLAMP, load_layout, simulate


def _episodes(n=10):
    room = Room(0)
    return room, room.sample(n, np.random.default_rng(42))


def test_timeline_matches_run_reflex():
    room, eps = _episodes()
    gates = room.oracle_gates(3.0)
    layout = load_layout(None)
    for name in ("fly", "distance"):
        m = make_reflex(name)
        for g in ({}, gates):
            tl = simulate(eps, m, g, layout)
            for rep, x in zip(eps, tl):
                r = run_reflex(m, rep, g.get(rep.pattern, 1.0))
                assert x["run"] == r
                assert x["run"]["triggered"] == bool(x["triggers"])
                # trigger steps index the sample at which the reflex fired
                for tt, k in zip(x["triggers"], x["trigger_steps"]):
                    assert abs(rep.ep.t[k] - tt) < 1e-12
                # robot only moves after the first trigger
                if x["triggers"]:
                    k0 = x["trigger_steps"][0]
                    assert np.all(x["backoff"][:k0] == 0) and x["backoff"].max() > 0.2
                else:
                    assert np.all(x["backoff"] == 0)
                # object distance agrees with the kit's sensor geometry where the sensor sees it
                dk = np.minimum(rep.ep.d_l, rep.ep.d_r)
                near = dk < D_CLAMP - 1e-9
                assert np.allclose(x["d"][near], dk[near])
                assert np.all(x["d"][~near] >= D_CLAMP - 1e-9)
                assert len(x["x"]) == len(rep.ep.t) == len(x["level"]) == len(x["pl"])


def test_html_builds_with_scoreboard(tmp_path):
    out = tmp_path / "index.html"
    d = sb.build(room_seed=0, gates_arg="table", out=out, n_test=30, n_train=30, n_show=4, workers=1,
                 use_cache=False, results_dir=tmp_path)
    s = out.read_text()
    assert "<canvas" in s and "Scoreboard" in s
    m = re.search(r"const DATA = (.*?);\n", s)
    data = json.loads(m.group(1))
    assert len(data["episodes"]) == 4 and len(data["scoreboard"]) == 5
    for r in d["scoreboard"]:
        assert r["label"] in s
        for k in ("catch_rate", "false_alarms_per_min", "reaction_ms"):
            for cond in ("ungated", "gated"):
                assert f">{sb.fmt(r[cond][k], k)}<" in s


def test_gates_file(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps({"gates": {"3": 2.5, "4": 1.5}, "source": "mushroom body"}))
    g, src = sb.load_gates(p)
    assert g == {3: 2.5, 4: 1.5} and src == "mushroom body"
