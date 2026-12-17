"""Hive tests. FastAPI's TestClient needs httpx, which is not installed (and we may not add
packages), so the HTTP tests run the real app under uvicorn in a thread and use `requests`."""
import math
import random
import socket
import threading
import time

import pytest
import requests

from vdog.hive.client import HiveClient
from vdog.hive.layout import DEFAULT_LAYOUT, Grid, load_layout, route
from vdog.hive.server import HiveState, create_app

TRUE = [("exit", 0.12, 4.6), ("exit", 7.88, 3.0), ("extinguisher", 3.0, 5.85), ("extinguisher", 4.2, 0.15)]


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture()
def server(tmp_path):
    import uvicorn

    state = tmp_path / "hive_state.json"
    app = create_app(None, str(state))
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            requests.get(url + "/state", timeout=0.2)
            break
        except Exception:
            time.sleep(0.05)
    yield url, app, state
    srv.should_exit = True
    th.join(timeout=5)


def _noisy_sightings(post, rng, n=8, sig=0.15):
    for dog in ("A", "B"):
        for kind, x, y in TRUE:
            for _ in range(n):
                post({"dog": dog, "kind": kind, "x": x + rng.gauss(0, sig), "y": y + rng.gauss(0, sig),
                      "confidence": rng.uniform(0.4, 0.9)})


def test_merge_rule_two_dogs():
    h = HiveState(load_layout(None))
    _noisy_sightings(h.sighting, random.Random(1))
    lms = h.snapshot()["landmarks"]
    assert len(lms) == len(TRUE)
    for kind, x, y in TRUE:
        m = [l for l in lms if l["kind"] == kind and math.dist((l["x"], l["y"]), (x, y)) < 0.25]
        assert len(m) == 1
        assert m[0]["dogs"] == ["A", "B"] and m[0]["n_sightings"] == 16
        assert m[0]["confidence"] > 0.9


def test_two_dog_agreement_boosts_confidence():
    one, two = HiveState(load_layout(None)), HiveState(load_layout(None))
    for d in ("A", "A"):
        one.sighting({"dog": d, "kind": "exit", "x": 1, "y": 1, "confidence": 0.5})
    for d in ("A", "B"):
        two.sighting({"dog": d, "kind": "exit", "x": 1, "y": 1, "confidence": 0.5})
    c1, c2 = one.snapshot()["landmarks"][0]["confidence"], two.snapshot()["landmarks"][0]["confidence"]
    assert c2 > c1
    # different kinds at the same spot never merge; same kind 1 m apart stays separate
    two.sighting({"dog": "A", "kind": "extinguisher", "x": 1, "y": 1, "confidence": 0.5})
    two.sighting({"dog": "A", "kind": "exit", "x": 2.2, "y": 1, "confidence": 0.5})
    assert len(two.snapshot()["landmarks"]) == 3


def test_route_nearest_exit_avoids_boxes():
    lay = load_layout(None)
    g = Grid(lay)
    exits = [{"id": "L1", "kind": "exit", "x": 0.12, "y": 4.6, "confidence": 0.9},
             {"id": "L2", "kind": "exit", "x": 7.88, "y": 3.0, "confidence": 0.9}]
    r = route(g, 1.8, 1.4, exits)          # just below the table; west exit is nearer
    assert r["exit"]["id"] == "L1"
    assert r["path"][-1] == [0.12, 4.6]
    assert r["length_m"] >= math.dist((1.8, 1.4), (0.12, 4.6)) - 1e-6
    # densely sample the route: never inside an (un-inflated) box
    p = r["path"]
    for a, b in zip(p, p[1:]):
        for k in range(51):
            x, y = a[0] + (b[0] - a[0]) * k / 50, a[1] + (b[1] - a[1]) * k / 50
            for bx in lay["boxes"]:
                assert not (bx["x"] <= x <= bx["x"] + bx["w"] and bx["y"] <= y <= bx["y"] + bx["h"])
    r2 = route(g, 6.9, 2.0, exits)
    assert r2["exit"]["id"] == "L2"
    assert route(g, 1, 1, [])["path"] == []


def test_http_route_and_synapses(server):
    url, app, _ = server
    a, b = HiveClient(url, "A"), HiveClient(url, "B")
    for _ in range(4):
        a.sighting("exit", 0.12, 4.6, confidence=0.8)
        b.sighting("exit", 7.88, 3.0, confidence=0.8)
    a.sighting("exit", 4.0, 0.2, confidence=0.1)  # weak: below 0.3, must not be routed to
    r = requests.get(url + "/route", params={"x": 4.0, "y": 0.8}).json()
    assert r["exit"]["x"] in (0.12, 7.88) and r["length_m"] > 1.0

    s1 = a.push_synapses("exit", 7, idx=[1, 2, 3], dw=[0.1, 0.2, 0.3])["seq"]
    s2 = b.push_synapses("extinguisher", 9, idx=list(range(1243)), dw=[0.01] * 1243)["seq"]
    s3 = a.push_synapses("exit", 7, idx=[4], dw=[0.5])["seq"]
    got = b.pull_synapses()                    # B sees only A's deltas, with full payload
    assert [i["seq"] for i in got] == [s1, s3] and got[0]["delta"]["idx"] == [1, 2, 3]
    assert b.pull_synapses() == []             # since advanced
    got_a = requests.get(url + "/synapses", params={"since": s1, "not_from": "A"}).json()
    assert [i["seq"] for i in got_a["items"]] == [s2] and got_a["items"][0]["n_weights"] == 1243
    assert got_a["seq"] == s3
    st = requests.get(url + "/state").json()
    assert [e["n_weights"] for e in st["synapse_log"]] == [3, 1243, 1]
    assert "delta" not in st["synapse_log"][0]
    assert requests.get(url + "/").text.count("HiveFly") >= 1


def test_state_persistence_round_trip(server, tmp_path):
    url, app, state = server
    c = HiveClient(url, "A")
    for i in range(20):
        c.pose(1 + 0.1 * i, 1.0, 0.0, gait="wkF")
    c.sighting("exit", 0.12, 4.6, confidence=0.9)
    c.push_synapses("exit", 1, idx=[5, 6], dw=[0.1, 0.1])
    app.state.hive.save()
    h2 = HiveState(load_layout(None), str(state))
    s1, s2 = app.state.hive.snapshot(), h2.snapshot()
    for k in ("dogs", "landmarks", "synapse_log"):
        assert s1[k] == s2[k]
    assert h2.pull_synapses(0, "B")["items"][0]["delta"]["idx"] == [5, 6]
    assert len(s2["dogs"]["A"]["path"]) >= 15
    requests.post(url + "/reset")
    assert requests.get(url + "/state").json()["landmarks"] == []


def test_client_swallows_errors():
    c = HiveClient("http://127.0.0.1:9", "A", timeout=0.05)
    t = time.time()
    assert c.pose(1, 2, 3) is None and c.pull_synapses() == [] and c.state() is None
    assert time.time() - t < 2 and not c.ok
