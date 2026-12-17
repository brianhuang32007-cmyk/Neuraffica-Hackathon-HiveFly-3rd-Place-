"""Analyse farm output: bootstrap CIs over seeds, results table, figures.

    python -m vdog.analysis results/sweep.jsonl [more.jsonl ...] [--out results]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = [
    ("catch_rate", "Catch rate"),
    ("false_alarms_per_min", "False alarms / min"),
    ("reaction_ms", "Reaction (ms)"),
]


def cfg_key(cfg: dict) -> str:
    from vdog.farm import cfg_key as k

    return k(cfg)


def load(paths) -> tuple[pd.DataFrame, list]:
    """Load one or more JSONL files. Returns (runs dataframe, error rows). Later duplicates win."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    rows, errors = {}, []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in r:
                errors.append(r)
                continue
            rows[cfg_key(r["cfg"])] = r
    recs = []
    for r in rows.values():
        rec = {f"cfg_{k}": v for k, v in r["cfg"].items()}
        rec.update({k: v for k, v in r.items() if k not in ("cfg",)})
        recs.append(rec)
    df = pd.DataFrame(recs)
    if len(df) and "group" not in df:
        from vdog.farm import group_label

        df["group"] = [group_label(r["cfg"]) for r in rows.values()]
    return df, errors


def bootstrap_ci(x, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    m = float(x.mean())
    if len(x) == 1:
        return m, m, m
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return m, float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def group_order(groups) -> list:
    """Headline groups first: fly+VD flywire plastic, controls, then baselines."""
    def rank(g):
        order = [
            "fly + VD[flywire,plastic]", "fly + table", "fly + no memory",
            "fly + VD[shuffled,plastic]", "fly + VD[random,plastic]",
            "fly + VD[flywire,plasticity_off]", "fly + VD[flywire,unpaired]",
        ]
        if g in order:
            return (0, order.index(g), g)
        if "VD[" in g:
            return (1, 0, g)
        return (2, 0, g)

    return sorted(set(groups), key=rank)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for g in group_order(df["group"]):
        sub = df[df["group"] == g]
        rec = {"group": g, "n_seeds": int(len(sub))}
        for m, _ in METRICS:
            b, a = sub[f"before_{m}"].astype(float), sub[f"after_{m}"].astype(float)
            for name, vals in (("before", b), ("after", a), ("change", a - b)):
                mean, lo, hi = bootstrap_ci(vals.values)
                rec[f"{m}_{name}"] = mean
                rec[f"{m}_{name}_lo"] = lo
                rec[f"{m}_{name}_hi"] = hi
        if "sim_seconds" in sub:
            rec["sim_seconds"] = float(sub["sim_seconds"].mean())
        rec["wall_seconds"] = float(sub["wall_seconds"].mean())
        out.append(rec)
    return pd.DataFrame(out)


def _fmt(mean, lo, hi, digits):
    if not np.isfinite(mean):
        return "n/a"
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def write_table(summary: pd.DataFrame, out_dir: Path, n_errors: int = 0):
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "table.csv", index=False)
    digits = {"catch_rate": 3, "false_alarms_per_min": 2, "reaction_ms": 1}
    cols = ["Group", "n"]
    for m, label in METRICS:
        cols += [f"{label} before", f"{label} after", f"{label} change"]
    lines = [
        "# VirtualDish Dog results",
        "",
        "Mean over seeds with bootstrap 95% CI in brackets. Same held-out test set before and "
        "after training; change = paired after - before.",
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "|".join(["---"] * len(cols)) + "|",
    ]
    for _, r in summary.iterrows():
        cells = [r["group"], str(r["n_seeds"])]
        for m, _ in METRICS:
            for nm in ("before", "after", "change"):
                cells.append(_fmt(r[f"{m}_{nm}"], r[f"{m}_{nm}_lo"], r[f"{m}_{nm}_hi"], digits[m]))
        lines.append("| " + " | ".join(cells) + " |")
    if n_errors:
        lines += ["", f"{n_errors} run(s) failed and are excluded (see the JSONL 'error' field)."]
    (out_dir / "table.md").write_text("\n".join(lines) + "\n")


def _curves(df: pd.DataFrame, metric: str) -> dict:
    """group -> (n_train array, mean, lo, hi) aggregated over seeds."""
    res = {}
    for g in group_order(df["group"]):
        pts = {}
        for curve in df.loc[df["group"] == g, "curve"]:
            for pt in curve or []:
                pts.setdefault(int(pt["n_train"]), []).append(pt.get(metric))
        if not pts:
            continue
        ns = sorted(pts)
        stats = np.array([bootstrap_ci([v for v in pts[n] if v is not None]) for n in ns])
        res[g] = (np.array(ns), stats[:, 0], stats[:, 1], stats[:, 2])
    return res


def _colors(groups):
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("tab20")
    return {g: cmap(i % 20) for i, g in enumerate(groups)}


def plot_learning_curves(df: pd.DataFrame, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = group_order(df["group"])
    colors = _colors(groups)
    main = [g for g in groups if "VD[" not in g or g == "fly + VD[flywire,plastic]"]
    vd = [g for g in groups if "VD[" in g]
    panels = [(main, "Memory vs baselines")] + ([(vd, "VirtualDish controls (wiring, plasticity)")] if vd else [])
    fig, axes = plt.subplots(2, len(panels), figsize=(7.5 * len(panels), 8.5), squeeze=False)
    for j, (gs, title) in enumerate(panels):
        for i, (metric, label) in enumerate([("false_alarms_per_min", "False alarms / min"),
                                             ("catch_rate", "Catch rate")]):
            ax = axes[i, j]
            cur = _curves(df, metric)
            for g in gs:
                if g not in cur:
                    continue
                n, m, lo, hi = cur[g]
                lw = 2.6 if g == "fly + VD[flywire,plastic]" else 1.6
                ax.plot(n, m, marker="o", ms=3, lw=lw, color=colors[g], label=g)
                ax.fill_between(n, lo, hi, color=colors[g], alpha=0.15, lw=0)
            ax.set_xlabel("Training episodes")
            ax.set_ylabel(label)
            if i == 0:
                ax.set_title(title)
            if metric == "catch_rate":
                ax.set_ylim(-0.02, 1.02)
            else:
                ax.set_ylim(bottom=0)
            ax.grid(alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, j].legend(fontsize=8, frameon=False, loc="upper right")
    fig.suptitle("Learning the room: held-out test set, mean and 95% bootstrap CI over seeds", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bars(summary: pd.DataFrame, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = list(summary["group"])
    colors = _colors(groups)
    y = np.arange(len(groups))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.45 * len(groups) + 1.8), sharey=True)
    for ax, (m, label) in zip(axes, [("false_alarms_per_min", "False alarms / min (lower is better)"),
                                     ("catch_rate", "Catch rate (higher is better)")]):
        a = summary[f"{m}_after"].values
        err = np.vstack([a - summary[f"{m}_after_lo"].values, summary[f"{m}_after_hi"].values - a])
        ax.barh(y, a, xerr=np.nan_to_num(err), color=[colors[g] for g in groups], alpha=0.85,
                capsize=3, label="after training")
        ax.scatter(summary[f"{m}_before"].values, y, marker="|", s=250, color="black", zorder=3,
                   label="before training")
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        if m == "catch_rate":
            ax.set_xlim(0, 1.05)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(groups)
    axes[1].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("After training, held-out test set (bars: mean and 95% CI; ticks: before)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analyse(paths, out_dir="results") -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df, errors = load(paths)
    if df.empty:
        raise SystemExit(f"no successful runs in {paths} ({len(errors)} errors)")
    summary = summarise(df)
    write_table(summary, out_dir, n_errors=len(errors))
    plot_learning_curves(df, out_dir / "learning_curves.png")
    plot_bars(summary, out_dir / "bars.png")
    print(f"[analysis] {len(df)} runs, {len(errors)} errors, {summary.shape[0]} groups -> "
          f"{out_dir}/table.md, table.csv, learning_curves.png, bars.png")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Analyse VirtualDish Dog sweep output")
    ap.add_argument("paths", nargs="+", help="one or more sweep JSONL files (shards are merged)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    summary = analyse(a.paths, a.out)
    print((Path(a.out) / "table.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
