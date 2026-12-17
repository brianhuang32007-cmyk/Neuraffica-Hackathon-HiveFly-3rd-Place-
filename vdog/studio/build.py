"""Build Reflex Studio: one self-contained HTML page (inline JS/CSS/JSON) for the demo video.

    .venv/bin/python -m vdog.studio.build [--room-seed 0] [--gates path.json]
                                          [--out results/studio/index.html]

Gates source (``--gates``): a JSON file {pattern: gate} or {"gates": {...}, "source": "..."};
default ``results/studio/gates.json`` if it exists, else a TableMemory trained on the room's
training stream (same protocol as vdog.farm: one labelled presentation per training episode,
keyed by the classified pattern). Pass ``--gates table`` to force the TableMemory gates.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..baselines import TableMemory
from ..episodes import N_PATTERNS, PATTERNS, THREAT_PATTERNS, classify_pattern
from ..reflex import REFLEXES, evaluate, make_reflex
from ..room import Room
from .sim import BEAM_HALF_ANGLE, BEAM_RANGE, lane_dir, lane_length, load_layout, sensor_pos, simulate

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "results" / "studio" / "index.html"
DEFAULT_GATES = ROOT / "results" / "studio" / "gates.json"
REFLEX_LABEL = {
    "fly": "Fly connectome (FlyWire)",
    "rewired": "Rewired connectome (shuffled)",
    "random": "Random network",
    "distance": "Distance threshold",
    "speed": "Approach-speed threshold",
}


# ----------------------------------------------------------------------------- episodes, gates

def room_streams(room_seed: int, n_test: int = 200, n_train: int = 60, seed: int = 0):
    """Test / training episodes with vdog.farm's seeding convention."""
    room = Room(room_seed)
    test = room.sample(n_test, np.random.default_rng([room_seed, 7777]))
    train = room.sample(n_train, np.random.default_rng([room_seed, seed, 1]))
    return room, test, train


def table_gates(train) -> dict[int, float]:
    mem = TableMemory(n_patterns=N_PATTERNS)
    for rep in train:
        mem.present(classify_pattern(rep), "threat" if rep.threat else "safe")
    return {p: mem.gate(p) for p in range(N_PATTERNS)}


def load_gates(path) -> tuple[dict[int, float], str]:
    data = json.loads(Path(path).read_text())
    src = f"loaded from {Path(path).name}"
    if isinstance(data, dict) and "gates" in data:
        src = data.get("source", src)
        data = data["gates"]
    if isinstance(data, list):
        data = dict(enumerate(data))
    return {int(k): float(v) for k, v in data.items()}, str(src)


def resolve_gates(arg, train) -> tuple[dict[int, float], str]:
    if arg and arg != "table":
        return load_gates(arg)
    if arg is None and DEFAULT_GATES.exists():
        return load_gates(DEFAULT_GATES)
    return table_gates(train), f"TableMemory baseline, trained on {len(train)} episodes"


# ----------------------------------------------------------------------------- scoreboard

def _score_job(args):
    name, episodes, gates = args
    m = make_reflex(name)
    return name, evaluate(m, episodes), evaluate(m, episodes, gates)


def scoreboard(test, gates, workers: int = 2, cache_path: Path | None = None, key: str = "") -> list[dict]:
    cache = {}
    if cache_path and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except Exception:
            cache = {}
    if key in cache:
        return cache[key]
    jobs = [(n, test, gates) for n in REFLEXES]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=min(workers, 2)) as ex:  # sweep is running: <= 2
            res = list(ex.map(_score_job, jobs))
    else:
        res = [_score_job(j) for j in jobs]
    rows = [{"reflex": n, "label": REFLEX_LABEL[n], "ungated": a, "gated": b} for n, a, b in res]
    if cache_path:
        cache[key] = rows
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(_clean(cache)))
    return rows


# ----------------------------------------------------------------------------- showcase

def pick_showcase(room, test, gates, n_show: int = 12, per_pattern: int = 2):
    """~12 episodes covering every pattern in the room: harmless ones where the ungated fly
    reflex flinches and the gated one does not come first, threats caught by both."""
    fly = make_reflex("fly")
    from ..reflex import run_reflex

    by_pat: dict[int, list] = {}
    for rep in test:
        by_pat.setdefault(rep.pattern, []).append(rep)
    chosen: dict[int, list] = {}
    for p in sorted(by_pat):
        eps = by_pat[p]
        good, ok = [], []
        for rep in eps[:40]:
            b = run_reflex(fly, rep, 1.0)
            a = run_reflex(fly, rep, gates.get(p, 1.0))
            if rep.threat:
                (good if (b["hit"] and a["hit"]) else ok).append(rep)
            else:
                (good if (b["false_alarm"] and not a["false_alarm"]) else ok).append(rep)
            if len(good) >= per_pattern + 1:
                break
        chosen[p] = (good + ok)[: per_pattern + 1]
    harm = [p for p in sorted(chosen) if p in room.harmless]
    thr = [p for p in sorted(chosen) if p not in room.harmless]
    seq = []
    rnd = 0
    while len(seq) < n_show and any(chosen.values()):
        for group in (harm, thr):
            for p in group:
                if len(chosen[p]) > 0 and sum(r.pattern == p for r in seq) <= rnd:
                    seq.append(chosen[p].pop(0))
                    if len(seq) >= n_show:
                        break
            if len(seq) >= n_show:
                break
        rnd += 1
        if rnd > n_show:
            break
    return _interleave(seq, room)


def _interleave(seq, room):
    h = [r for r in seq if not r.threat]
    t = [r for r in seq if r.threat]
    out = []
    while h or t:
        if h:
            out.append(h.pop(0))
        if t:
            out.append(t.pop(0))
    return out


# ----------------------------------------------------------------------------- page data

def _clean(x, nd: int = 4):
    if isinstance(x, dict):
        return {str(k): _clean(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v, nd) for v in x]
    if isinstance(x, np.ndarray):
        return [_clean(v, nd) for v in x.tolist()]
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return None if not math.isfinite(x) else round(x, nd)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def episode_payload(before: dict, after: dict, layout: dict) -> dict:
    keys = ("pattern", "name", "story", "kind", "side", "threat", "speed", "t_gt", "t", "d", "x",
            "y", "pl", "pr", "icon", "object")
    ep = {k: before[k] for k in keys}
    ep["u"] = lane_dir(layout, before["side"]).tolist()
    for tag, tl in (("before", before), ("after", after)):
        ep[tag] = {k: tl[k] for k in ("gate", "level", "threshold", "triggers", "trigger_steps",
                                      "trigger_labels", "backoff", "outcome")}
        ep[tag]["reaction_ms"] = tl["run"]["reaction_ms"]
    return ep


def read_results_table(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return None
    return {"header": rows[0], "rows": rows[1:], "path": str(path.relative_to(ROOT))}


def _img(path: Path) -> str | None:
    if path.exists() and path.stat().st_size < 3_000_000:
        return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
    return None


def build(room_seed: int = 0, gates_arg=None, out=DEFAULT_OUT, n_test: int = 200, n_train: int = 60,
          n_show: int = 12, workers: int = 2, layout_path="room/layout.json", use_cache: bool = True,
          results_dir: Path = ROOT / "results") -> dict:
    out = Path(out)
    layout = load_layout(ROOT / layout_path if not Path(layout_path).is_absolute() else layout_path)
    room, test, train = room_streams(room_seed, n_test, n_train)
    gates, gates_src = resolve_gates(gates_arg, train)
    key = hashlib.sha1(json.dumps([room_seed, n_test, sorted(gates.items())]).encode()).hexdigest()[:16]
    board = scoreboard(test, gates, workers, (out.parent / "scoreboard_cache.json") if use_cache else None, key)

    show = pick_showcase(room, test, gates, n_show)
    fly = make_reflex("fly")
    before = simulate(show, fly, {}, layout)
    after = simulate(show, fly, gates, layout)
    episodes = [episode_payload(b, a, layout) for b, a in zip(before, after)]

    s = sensor_pos(layout)
    patterns = []
    for p in range(N_PATTERNS):
        spec = PATTERNS[p]
        L = lane_length(layout, spec["side"])
        u = lane_dir(layout, spec["side"])
        patterns.append({
            "id": p, "name": spec["name"], "story": spec["story"], "kind": spec["kind"],
            "side": spec["side"], "present": p in room.patterns, "harmless": p in room.harmless,
            "threat": p in THREAT_PATTERNS, "freq": float(room.freq[p]), "gate": float(gates.get(p, 1.0)),
            "lane": [s.tolist(), (s + L * u).tolist()],
        })
    data = {
        "layout": layout,
        "sensor": s.tolist(),
        "beam": {"range": BEAM_RANGE, "half_angle": BEAM_HALF_ANGLE},
        "room_seed": room_seed,
        "gates_source": gates_src,
        "n_test": len(test),
        "n_threat": int(sum(r.threat for r in test)),
        "patterns": patterns,
        "episodes": episodes,
        "scoreboard": board,
        "results_table": read_results_table(results_dir / "table.csv"),
        "figures": [x for x in (_img(results_dir / "bars.png"), _img(results_dir / "learning_curves.png")) if x],
    }
    data = _clean(data)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(data))
    return data


def render_html(data: dict) -> str:
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = TEMPLATE.replace("/*__DATA__*/null", blob)
    return page.replace("__SCOREBOARD_STATIC__", static_scoreboard(data))


def fmt(v, kind):
    if v is None:
        return "n/a"
    if kind == "catch_rate":
        return f"{100 * v:.0f}%"
    if kind == "false_alarms_per_min":
        return f"{v:.2f}"
    return f"{v:.0f}"


def static_scoreboard(data: dict) -> str:
    """Server-rendered scoreboard (numbers are in the HTML even without JS)."""
    rows = []
    for r in data["scoreboard"]:
        cls = ' class="hl"' if r["reflex"] == "fly" else ""
        cells = [f"<th scope=row>{html.escape(r['label'])}</th>"]
        for m in ("catch_rate", "false_alarms_per_min", "reaction_ms"):
            a, b = fmt(r["ungated"][m], m), fmt(r["gated"][m], m)
            cells.append(f"<td>{a}</td><td class=g>{b}</td>")
        rows.append(f"<tr{cls}>{''.join(cells)}</tr>")
    return "\n".join(rows)


TEMPLATE = (Path(__file__).with_name("template.html")).read_text()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--room-seed", type=int, default=0)
    ap.add_argument("--gates", default=None, help="gates JSON path, or 'table' for TableMemory")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--n-train", type=int, default=60)
    ap.add_argument("--n-show", type=int, default=12)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--layout", default="room/layout.json")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args(argv)
    d = build(a.room_seed, a.gates, a.out, a.n_test, a.n_train, a.n_show, a.workers, a.layout,
              not a.no_cache)
    print(f"wrote {a.out}  ({len(d['episodes'])} episodes, gates: {d['gates_source']})")
    for r in d["scoreboard"]:
        u, g = r["ungated"], r["gated"]
        print(f"  {r['reflex']:<9} catch {fmt(u['catch_rate'], 'catch_rate'):>5} -> {fmt(g['catch_rate'], 'catch_rate'):>5}"
              f"   FA/min {fmt(u['false_alarms_per_min'], 'false_alarms_per_min'):>6} -> "
              f"{fmt(g['false_alarms_per_min'], 'false_alarms_per_min'):>6}"
              f"   reaction {fmt(u['reaction_ms'], 'r')} -> {fmt(g['reaction_ms'], 'r')} ms")


if __name__ == "__main__":
    main()
