"""A room: which recurring approach patterns occur at the robot's post, how often, and which
are harmless here. Different seeds = different rooms, so a learned gate is room-specific.

Optional ``layout``: {"width_m", "depth_m", "boxes": [(x0, y0, x1, y1), ...], "post": (x, y)}
in metres (robot faces +y). Stored and drawn by ``render_room``; it does not change the
episodes.
"""

from __future__ import annotations

import numpy as np

from .episodes import N_PATTERNS, PATTERNS, THREAT_PATTERNS, RoomEpisode, make_pattern_episode
from .reflex import evaluate, make_reflex, run_reflex  # noqa: F401  (re-exported)

HARMLESS_PATTERNS = tuple(p for p in range(N_PATTERNS) if p not in THREAT_PATTERNS)
THREAT_SHARE = (0.2, 0.35)  # fraction of episodes that are real threats in a room


class Room:
    def __init__(self, seed: int, layout: dict | None = None):
        self.seed = int(seed)
        self.layout = layout
        rng = np.random.default_rng(10_000 + self.seed)
        # every room has >= 1 threat and >= 2 harmless patterns; the rest occur by coin flip
        thr = list(THREAT_PATTERNS)
        harm = list(HARMLESS_PATTERNS)
        occ = {int(rng.choice(thr))} | {int(x) for x in rng.choice(harm, 2, replace=False)}
        occ |= {p for p in range(N_PATTERNS) if p not in occ and rng.random() < 0.6}
        self.patterns = sorted(occ)
        self.harmless: set[int] = {p for p in self.patterns if p not in THREAT_PATTERNS}
        threats = [p for p in self.patterns if p in THREAT_PATTERNS]
        share = rng.uniform(*THREAT_SHARE)
        freq = np.zeros(N_PATTERNS)
        freq[threats] = share * rng.dirichlet(np.ones(len(threats)))
        hl = sorted(self.harmless)
        freq[hl] = (1 - share) * rng.dirichlet(2 * np.ones(len(hl)))
        self.freq = freq

    @classmethod
    def from_rectangle(cls, width_m: float, depth_m: float, boxes=(), seed: int = 0,
                       post=None) -> Room:
        layout = {
            "width_m": float(width_m),
            "depth_m": float(depth_m),
            "boxes": [tuple(map(float, b)) for b in boxes],
            "post": tuple(post) if post is not None else (width_m / 2, depth_m / 3),
        }
        return cls(seed, layout)

    def sample(self, n: int, rng: np.random.Generator) -> list[RoomEpisode]:
        pats = rng.choice(N_PATTERNS, size=n, p=self.freq)
        return [make_pattern_episode(int(p), rng) for p in pats]

    def oracle_gates(self, gate: float = 3.0) -> dict[int, float]:
        """Large gate on this room's harmless patterns, 1 elsewhere (upper bound for memory)."""
        return {p: (gate if p in self.harmless else 1.0) for p in range(N_PATTERNS)}

    def __repr__(self) -> str:
        f = ", ".join(f"{p}:{self.freq[p]:.2f}" for p in self.patterns)
        return f"Room(seed={self.seed}, freq={{{f}}}, harmless={sorted(self.harmless)})"


# lane direction (unit vector the object travels along, robot frame: +y = forward, -x = left)
_LANE_ANGLE = {0: 90.0, 1: 150.0, -1: 30.0}  # head-on, from the left, from the right


def render_room(room: Room, path: str) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    lay = room.layout or {"width_m": 6.0, "depth_m": 5.0, "boxes": [], "post": (3.0, 1.6)}
    W, D = lay["width_m"], lay["depth_m"]
    px, py = lay["post"]
    fig, ax = plt.subplots(figsize=(5, 5 * D / W + 0.6))
    ax.add_patch(Rectangle((0, 0), W, D, fill=False, lw=2, ec="#333"))
    for x0, y0, x1, y1 in lay["boxes"]:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#bbb"))
    ax.plot(px, py, "s", ms=12, color="#1f4e8c", zorder=5)
    ax.annotate("robot", (px, py), (px + 0.15, py - 0.35), fontsize=8)
    seen = {}
    for p in room.patterns:
        spec = PATTERNS[p]
        k = seen.setdefault(spec["side"], 0)
        seen[spec["side"]] += 1
        a = np.deg2rad(_LANE_ANGLE[spec["side"]] + (k - 0.5) * 10)
        L = min(W, D) * 0.4
        sx, sy = px + L * np.cos(a), py + L * np.sin(a)
        stop = 0.25 if spec["kind"] == "approach" else 0.6
        ex, ey = px + stop * np.cos(a), py + stop * np.sin(a)
        col = "#c0392b" if p not in room.harmless else "#27ae60"
        ax.annotate("", (ex, ey), (sx, sy),
                    arrowprops={"arrowstyle": "-|>", "color": col,
                                "lw": 1 + 8 * room.freq[p]})
        ax.text(sx, sy, f"{p}", color=col, fontsize=9, ha="center", va="center",
                bbox={"fc": "white", "ec": col, "pad": 1.5})
    ax.set_xlim(-0.2, W + 0.2)
    ax.set_ylim(-0.2, D + 0.2)
    ax.set_aspect("equal")
    ax.set_title(f"Room seed {room.seed}: red = threat lane, green = harmless\n"
                 "(arrow width = frequency)", fontsize=9)
    ax.set_xlabel("m")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
