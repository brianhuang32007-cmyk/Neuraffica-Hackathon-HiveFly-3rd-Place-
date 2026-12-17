"""OPTIONAL Modal variant of the farm. UNTESTED: written without a Modal login; expect to fix
small things on first run. The local farm (python -m vdog.farm) is the supported path.

    pip install modal && modal setup
    modal run -m vdog.modal_app --seeds 10            # writes results/sweep_modal.jsonl locally
    modal run -m vdog.modal_app --seeds 2 --quick

The image copies the three local source trees (this repo, the flybrain kit, VirtualDish main
checkout) and pip-installs them, mirroring the local .venv. Each container runs run_one in its
own process, so Brian2 caches never collide.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

VDOG_DIR = Path(__file__).resolve().parent.parent
KIT_DIR = Path(os.environ.get("FLYBRAIN_DIR", VDOG_DIR.parent / "flybrain"))
VDISH_DIR = Path(os.environ.get("VIRTUALDISH_DIR", VDOG_DIR.parent / "virtualdish"))

_IGNORE = [".git", ".venv", "**/__pycache__", "**/*.pyc", "results", "logs", "**/node_modules",
           "**/.mypy_cache", "**/.pytest_cache", "CLAUDE.md"]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential", "g++")
    .pip_install("numpy==1.26.4", "cython==3.0.11", "brian2==2.8.0.4", "scipy", "pandas",
                 "matplotlib")
    .add_local_dir(str(KIT_DIR), remote_path="/src/flybrain", copy=True, ignore=_IGNORE)
    .add_local_dir(str(VDISH_DIR), remote_path="/src/virtualdish", copy=True, ignore=_IGNORE)
    .run_commands(
        "pip install -e /src/flybrain/packages/flybrain-data "
        "-e /src/flybrain/packages/flybrain-models",
        "pip install -e /src/virtualdish",
    )
    .env({"OMP_NUM_THREADS": "1", "PYTHONPATH": "/src/vdog"})
    .add_local_dir(str(VDOG_DIR / "vdog"), remote_path="/src/vdog/vdog", ignore=_IGNORE)
)

app = modal.App("virtualdish-dog-farm", image=image)


@app.function(cpu=1.0, memory=2048, timeout=60 * 60, retries=1)
def run_one_remote(cfg: dict) -> dict:
    from vdog.farm import _init_worker, run_one

    _init_worker()
    return run_one(cfg)


@app.local_entrypoint()
def main(seeds: int = 10, quick: bool = False, out: str = "results/sweep_modal.jsonl"):
    from vdog.farm import QUICK, _load_done, cfg_key, default_grid

    grid = default_grid(range(seeds), **(QUICK if quick else {}))
    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(out_p)
    todo = [c for c in grid if cfg_key(c) not in done]
    print(f"[modal] {len(done)} done, {len(todo)} to run")
    with open(out_p, "a") as fh:
        for i, res in enumerate(run_one_remote.map(todo, order_outputs=False), start=1):
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            print(f"[modal {i}/{len(todo)}] {res.get('group')} seed={res['cfg'].get('seed')} "
                  f"{'ERROR' if 'error' in res else 'ok'}")
