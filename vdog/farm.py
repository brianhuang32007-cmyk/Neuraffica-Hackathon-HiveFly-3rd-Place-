"""Experiment farm: one run = one room, one memory, one training stream, before/after metrics.

    python -m vdog.farm --seeds 10 --workers 12            # full default grid
    python -m vdog.farm --seeds 2 --workers 4 --quick      # smoke test
    python -m vdog.farm --seeds 10 --shard 0/2             # half the grid (own output file)

Dependencies (Room, run_reflex, make_reflex, classify_pattern, RoomMemory) are imported lazily
from Agent A/B's modules so this file imports cleanly before they exist. Tests inject fakes via
`deps` (a dict, or the name of a module exposing get_deps(); a module name survives spawn).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

DEFAULTS = {
    "reflex": "fly",
    "memory": "virtualdish",
    "wiring": "flywire",
    "condition": "plastic",
    "seed": 0,
    "room_seed": None,  # None -> same as seed
    "n_train": 60,
    "n_test": 200,
    "eval_every": 10,
}

# ----------------------------------------------------------------------------- dependencies

_DEP_MODULES = ("vdog.room", "vdog.reflex", "vdog.episodes", "vdog.brain", "vdog")


def _find(name: str):
    errors = []
    for mod in _DEP_MODULES:
        try:
            m = importlib.import_module(mod)
        except ImportError as e:  # module not written yet
            errors.append(f"{mod}: {e}")
            continue
        if hasattr(m, name):
            return getattr(m, name)
    raise ImportError(f"could not find {name!r} in {_DEP_MODULES}: {errors}")


class _Deps:
    """Lazy dependency bag: explicit overrides first, then Agent A/B's real modules."""

    def __init__(self, overrides: dict | None = None):
        self._o = dict(overrides or {})

    def get(self, name: str, default=...):
        if name in self._o:
            return self._o[name]
        try:
            val = _find(name)
        except ImportError:
            if default is ...:
                raise
            val = default
        self._o[name] = val
        return val


def resolve_deps(deps=None) -> _Deps:
    if deps is None:
        return _Deps()
    if isinstance(deps, _Deps):
        return deps
    if isinstance(deps, str):
        return _Deps(importlib.import_module(deps).get_deps())
    return _Deps(deps)


def make_memory(cfg: dict, n_patterns: int, deps: _Deps):
    from vdog.baselines import NoMemory, TableMemory

    kind = cfg["memory"]
    if kind == "none":
        return NoMemory(n_patterns=n_patterns)
    if kind == "table":
        return TableMemory(n_patterns=n_patterns, k=cfg.get("table_k", 3.0))
    if kind == "virtualdish":
        RoomMemory = deps.get("RoomMemory")
        kw = dict(wiring=cfg["wiring"], condition=cfg["condition"], seed=cfg["seed"],
                  n_patterns=n_patterns)
        if "model" in cfg:
            kw["model"] = cfg["model"]
        return RoomMemory(**kw)
    if kind == "virtualdish_dan":
        # Reinforcement through the fly's own dopamine neurons (DAN->MBON anatomy), fixed readout.
        from vdog.brain_dan import RoomMemoryDAN
        return RoomMemoryDAN(wiring=cfg["wiring"], condition=cfg["condition"], seed=cfg["seed"],
                             n_patterns=n_patterns, k=cfg.get("dan_k", 20.0))
    raise ValueError(f"unknown memory {kind!r}")


def _classifier(deps: _Deps):
    """Returns (fn(rep) -> pattern, name). Falls back to the true label if B has no classifier."""
    fn = deps.get("classify_pattern", None)
    if fn is None:
        return (lambda rep: int(rep.pattern)), "oracle"

    def classify(rep):
        try:
            return int(fn(rep))
        except (AttributeError, TypeError):
            return int(fn(rep.ep))  # classifier may take the raw kit Episode instead

    return classify, "classify_pattern"


# ----------------------------------------------------------------------------- one run


def _duration_s(rep) -> float:
    d = getattr(getattr(rep, "ep", None), "duration", None)
    return float(d) if d else 5.0


def evaluate(model, test, test_pat, gates, run_reflex, cache: dict | None = None,
             gate_quantum: float = 0.0) -> dict:
    """Run the reflex on the held-out test set, gating each episode by its *classified* pattern.

    Kit convention (matches vdog.reflex.evaluate): false alarms per minute of scored time, using
    run_reflex's n_false_alarms / scored_s when present (threat episodes contribute their time
    outside the hit window); falls back to one alarm per flagged episode over full duration.
    """
    hits = threats = fas = fa_eps = nonthreat = 0
    secs = 0.0
    rts = []
    for rep, p in zip(test, test_pat):
        g = float(gates.get(p, 1.0)) if gates else 1.0
        if gate_quantum and g != 1.0:  # optional: snap gates to a grid so the cache hits more
            g = max(1.0, round(g / gate_quantum) * gate_quantum)
        if cache is None:
            r = run_reflex(model, rep, gate=g)
        else:  # the reflex is a deterministic function of (episode, gate): reuse earlier evals
            key = (id(rep), round(g, 4))
            if key not in cache:
                cache[key] = run_reflex(model, rep, gate=g)
            r = cache[key]
        fas += int(r.get("n_false_alarms", int(bool(r.get("false_alarm")))))
        secs += float(r["scored_s"]) if r.get("scored_s") is not None else _duration_s(rep)
        if rep.threat:
            threats += 1
            if r.get("hit"):
                hits += 1
                if r.get("reaction_ms") is not None:
                    rts.append(float(r["reaction_ms"]))
        else:
            nonthreat += 1
            fa_eps += int(bool(r.get("false_alarm")))
    minutes = secs / 60.0
    return {
        "catch_rate": hits / threats if threats else float("nan"),
        "false_alarms_per_min": fas / minutes if minutes else float("nan"),
        "false_alarm_rate": fa_eps / nonthreat if nonthreat else float("nan"),
        "reaction_ms": float(np.mean(rts)) if rts else float("nan"),
        "n_hits": hits, "n_threats": threats, "n_false_alarms": fas, "n_safe": nonthreat,
    }


def group_label(cfg: dict) -> str:
    mem = cfg.get("memory")
    if mem == "virtualdish":
        m = f"VD[{cfg.get('wiring')},{cfg.get('condition')}]"
    elif mem == "virtualdish_dan":
        m = f"VD-DAN[{cfg.get('wiring')},{cfg.get('condition')}]"
    else:
        m = {"table": "table", "none": "no memory"}.get(mem, str(mem))
    return f"{cfg.get('reflex')} + {m}"


def run_one(cfg: dict, deps=None) -> dict:
    """Run one configuration. Never raises: errors come back as {"error": traceback}."""
    cfg = {**DEFAULTS, **cfg}
    if cfg["room_seed"] is None:
        cfg["room_seed"] = cfg["seed"]
    t0 = time.time()
    try:
        d = resolve_deps(deps)
        Room = d.get("Room")
        run_reflex = d.get("run_reflex")
        make_reflex = d.get("make_reflex")
        n_pat = int(d.get("N_PATTERNS", 6))
        classify, classifier_name = _classifier(d)

        room = Room(int(cfg["room_seed"]))
        # held-out test set depends on the room only; training stream on room + run seed
        test = room.sample(int(cfg["n_test"]), np.random.default_rng([int(cfg["room_seed"]), 7777]))
        train = room.sample(int(cfg["n_train"]),
                            np.random.default_rng([int(cfg["room_seed"]), int(cfg["seed"]), 1]))
        test_pat = [classify(r) for r in test]

        model = make_reflex(cfg["reflex"], seed=int(cfg["seed"]))
        memory = make_memory(cfg, n_pat, d)

        cache = {} if cfg.get("cache_reflex", True) else None
        before = evaluate(model, test, test_pat, None, run_reflex, cache)
        gq = float(cfg.get("gate_quantum", 0.0) or 0.0)
        curve = [{"n_train": 0, **{k: before[k] for k in
                                   ("catch_rate", "false_alarms_per_min", "reaction_ms")}}]
        correct = 0
        after = before
        n_train = len(train)
        for i, rep in enumerate(train, start=1):
            p = classify(rep)
            correct += int(p == int(rep.pattern))
            memory.present(p, "threat" if rep.threat else "safe")
            if i % int(cfg["eval_every"]) == 0 or i == n_train:
                gates = {q: memory.gate(q) for q in range(n_pat)}
                after = evaluate(model, test, test_pat, gates, run_reflex, cache, gq)
                curve.append({"n_train": i, **{k: after[k] for k in
                                               ("catch_rate", "false_alarms_per_min", "reaction_ms")}})

        harmless = sorted(int(x) for x in getattr(room, "harmless", []))
        test_acc = float(np.mean([p == int(r.pattern) for r, p in zip(test, test_pat)])) if test else float("nan")
        out = {
            "cfg": cfg,
            "group": group_label(cfg),
            **{f"before_{k}": v for k, v in before.items()},
            **{f"after_{k}": v for k, v in after.items()},
            "curve": curve,
            "threat_value": {str(q): float(memory.threat_value(q)) for q in range(n_pat)},
            "gate": {str(q): float(memory.gate(q)) for q in range(n_pat)},
            "harmless": harmless,
            "classifier": classifier_name,
            "classify_acc_train": correct / n_train if n_train else float("nan"),
            "classify_acc_test": test_acc,
            "sim_seconds": float(memory.sim_seconds()),
            "reflex_calls": len(cache) if cache is not None else None,
            "wall_seconds": time.time() - t0,
            "pid": os.getpid(),
        }
        return json.loads(json.dumps(out, default=_json_default))
    except Exception:
        return {"cfg": cfg, "group": group_label(cfg), "error": traceback.format_exc(),
                "wall_seconds": time.time() - t0, "pid": os.getpid()}


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


# ----------------------------------------------------------------------------- sweep


def cfg_key(cfg: dict) -> str:
    c = {**DEFAULTS, **cfg}
    if c["room_seed"] is None:
        c["room_seed"] = c["seed"]
    return json.dumps(c, sort_keys=True, default=_json_default)


def _init_worker():
    """Per-process Brian2 cache so parallel cython compiles never race on one directory."""
    cache = Path(tempfile.gettempdir()) / "vdog_brian2_cache" / str(os.getpid())
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["VDOG_BRIAN2_CACHE"] = str(cache)
    try:
        from brian2 import prefs

        prefs.codegen.runtime.cython.cache_dir = str(cache)
        prefs.codegen.runtime.cython.multiprocess_safe = False  # private dir: no lock needed
    except Exception:
        pass


def _worker(args):
    cfg, deps = args
    return run_one(cfg, deps=deps)


def _load_done(out: Path, retry_errors: bool = True) -> set:
    done = set()
    if not out.exists():
        return done
    for line in out.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # partial last line from a killed run
        if retry_errors and "error" in row:
            continue
        done.add(cfg_key(row["cfg"]))
    return done


def sweep(grid, workers: int = 12, out: str = "results/sweep.jsonl", deps=None,
          retry_errors: bool = True, maxtasksperchild: int | None = None) -> int:
    """Run every cfg in grid not already in `out`; append one JSON line per finished run.

    deps must be None or a module name (string) so spawned workers can resolve it.
    Returns the number of runs executed now.
    """
    import multiprocessing as mp

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(out, retry_errors)
    seen, todo = set(done), []
    for cfg in grid:
        k = cfg_key(cfg)
        if k not in seen:
            seen.add(k)
            todo.append(cfg)
    total = len(todo)
    print(f"[farm] {len(done)} done in {out}, {total} to run on {workers} workers", flush=True)
    if not total:
        return 0
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(v, "1")  # inherited by spawned workers

    t0 = time.time()
    n_err = 0
    with open(out, "a") as fh:
        def write(i, res):
            nonlocal n_err
            fh.write(json.dumps(res, default=_json_default) + "\n")
            fh.flush()
            n_err += "error" in res
            el = time.time() - t0
            eta = el / i * (total - i)
            tag = "ERROR" if "error" in res else (
                f"FA/min {res.get('before_false_alarms_per_min', float('nan')):.2f}->"
                f"{res.get('after_false_alarms_per_min', float('nan')):.2f} "
                f"catch {res.get('before_catch_rate', float('nan')):.2f}->"
                f"{res.get('after_catch_rate', float('nan')):.2f}")
            print(f"[farm {i}/{total}] {res.get('group')} seed={res['cfg'].get('seed')} "
                  f"{res.get('wall_seconds', 0):.1f}s | {tag} | elapsed {el / 60:.1f}m "
                  f"eta {eta / 60:.1f}m errors {n_err}", flush=True)

        if workers <= 1:
            _init_worker()
            for i, cfg in enumerate(todo, start=1):
                write(i, run_one(cfg, deps=deps))
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(workers, initializer=_init_worker, maxtasksperchild=maxtasksperchild) as pool:
                for i, res in enumerate(pool.imap_unordered(_worker, [(c, deps) for c in todo]), start=1):
                    write(i, res)
    print(f"[farm] finished {total} runs in {(time.time() - t0) / 60:.1f} min, {n_err} errors", flush=True)
    return total


def default_grid(seeds=range(10), **overrides) -> list[dict]:
    grid = []
    for s in seeds:
        base = {"seed": int(s), "room_seed": int(s), **overrides}
        for w in ("flywire", "shuffled", "random"):
            for c in ("plastic", "plasticity_off", "unpaired"):
                grid.append({**base, "reflex": "fly", "memory": "virtualdish", "wiring": w, "condition": c})
        for reflex in ("fly", "distance", "speed"):
            for mem in ("table", "none"):
                grid.append({**base, "reflex": reflex, "memory": mem, "wiring": "na", "condition": "na"})
    return grid


QUICK = {"n_train": 20, "n_test": 60, "eval_every": 5}


def main(argv=None):
    ap = argparse.ArgumentParser(description="VirtualDish Dog experiment farm")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--quick", action="store_true", help="small n_train/n_test smoke run")
    ap.add_argument("--shard", default=None, help="i/N: run every N-th cfg starting at i")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--n-test", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--gate-quantum", type=float, default=None,
                    help="snap gates to this grid (e.g. 0.25) so reflex results are reused")
    ap.add_argument("--only", default=None, help="comma list of memory kinds to keep, e.g. table,none")
    a = ap.parse_args(argv)

    over = dict(QUICK) if a.quick else {}
    for k, v in (("n_train", a.n_train), ("n_test", a.n_test), ("eval_every", a.eval_every),
                 ("gate_quantum", a.gate_quantum)):
        if v is not None:
            over[k] = v
    grid = default_grid(range(a.seeds), **over)
    if a.only:
        keep = set(a.only.split(","))
        grid = [g for g in grid if g["memory"] in keep]
    out = a.out or ("results/sweep_quick.jsonl" if a.quick else "results/sweep.jsonl")
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        grid = grid[i::n]
        if a.out is None:
            out = out.replace(".jsonl", f"_shard{i}of{n}.jsonl")
    sweep(grid, workers=a.workers, out=out)


if __name__ == "__main__":
    sys.exit(main())
