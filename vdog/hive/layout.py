"""Room layout, occupancy grid (0.1 m) and A* routing for the Hive."""
from __future__ import annotations

import heapq
import json
import math
import os
from typing import Iterable

import numpy as np

CELL_M = 0.1
INFLATE_M = 0.2

DEFAULT_LAYOUT = {
    "width_m": 8.0,
    "depth_m": 6.0,
    "boxes": [
        {"x": 1.0, "y": 2.4, "w": 1.6, "h": 0.8, "label": "table"},
        {"x": 4.4, "y": 3.9, "w": 2.0, "h": 0.9, "label": "sofa"},
        {"x": 5.2, "y": 1.2, "w": 0.6, "h": 1.5, "label": "cabinet"},
    ],
    "starts": {
        "A": {"x": 1.0, "y": 1.0, "heading_deg": 90},
        "B": {"x": 7.0, "y": 1.0, "heading_deg": 90},
    },
}


def load_layout(path: str | None = None) -> dict:
    """Load a layout JSON file, or the default layout if missing/unreadable."""
    if path and os.path.exists(path):
        try:
            with open(path) as f:
                lay = json.load(f)
            lay.setdefault("boxes", [])
            lay.setdefault("starts", DEFAULT_LAYOUT["starts"])
            lay["width_m"] = float(lay.get("width_m", 8.0))
            lay["depth_m"] = float(lay.get("depth_m", 6.0))
            return lay
        except Exception:
            pass
    return json.loads(json.dumps(DEFAULT_LAYOUT))


class Grid:
    """Occupancy grid; True = blocked. Indexed [iy, ix]."""

    def __init__(self, layout: dict, cell: float = CELL_M, inflate: float = INFLATE_M):
        self.layout = layout
        self.cell = cell
        self.nx = int(round(layout["width_m"] / cell))
        self.ny = int(round(layout["depth_m"] / cell))
        self.raw = np.zeros((self.ny, self.nx), dtype=bool)  # boxes only, no inflation
        self.blocked = np.zeros((self.ny, self.nx), dtype=bool)
        for b in layout.get("boxes", []):
            self._mark(self.raw, b, 0.0)
            self._mark(self.blocked, b, inflate)

    def _mark(self, arr, b, pad):
        x0 = int(math.floor((b["x"] - pad) / self.cell))
        x1 = int(math.ceil((b["x"] + b["w"] + pad) / self.cell))
        y0 = int(math.floor((b["y"] - pad) / self.cell))
        y1 = int(math.ceil((b["y"] + b["h"] + pad) / self.cell))
        arr[max(0, y0):max(0, min(self.ny, y1)), max(0, x0):max(0, min(self.nx, x1))] = True

    def to_cell(self, x: float, y: float) -> tuple[int, int]:
        ix = min(self.nx - 1, max(0, int(x / self.cell)))
        iy = min(self.ny - 1, max(0, int(y / self.cell)))
        return ix, iy

    def to_xy(self, ix: int, iy: int) -> tuple[float, float]:
        return ((ix + 0.5) * self.cell, (iy + 0.5) * self.cell)

    def nearest_free(self, ix: int, iy: int) -> tuple[int, int]:
        if not self.blocked[iy, ix]:
            return ix, iy
        free = np.argwhere(~self.blocked)
        if len(free) == 0:
            return ix, iy
        d = (free[:, 0] - iy) ** 2 + (free[:, 1] - ix) ** 2
        fy, fx = free[int(np.argmin(d))]
        return int(fx), int(fy)

    def astar_multi(self, start_xy, goals_xy: Iterable[tuple[float, float]]):
        """A* from start to the nearest of several goals (8-connected, octile heuristic).

        Returns (cell_path, goal_index) or (None, None)."""
        goals = [self.nearest_free(*self.to_cell(*g)) for g in goals_xy]
        if not goals:
            return None, None
        s = self.nearest_free(*self.to_cell(*start_xy))
        goal_set = {g: i for i, g in enumerate(goals)}

        def h(c):
            best = 1e9
            for g in goals:
                dx, dy = abs(c[0] - g[0]), abs(c[1] - g[1])
                best = min(best, max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy))
            return best

        openh = [(h(s), 0.0, s)]
        gcost = {s: 0.0}
        parent = {s: None}
        closed = set()
        S2 = math.sqrt(2)
        nbrs = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1),
                (1, 1, S2), (1, -1, S2), (-1, 1, S2), (-1, -1, S2)]
        while openh:
            _, gc, c = heapq.heappop(openh)
            if c in closed:
                continue
            closed.add(c)
            if c in goal_set:
                path = []
                while c is not None:
                    path.append(c)
                    c = parent[c]
                return path[::-1], goal_set[path[0]]
            cx, cy = c
            for dx, dy, w in nbrs:
                nx_, ny_ = cx + dx, cy + dy
                if not (0 <= nx_ < self.nx and 0 <= ny_ < self.ny):
                    continue
                if self.blocked[ny_, nx_]:
                    continue
                if dx and dy and (self.blocked[cy, nx_] or self.blocked[ny_, cx]):
                    continue  # no corner cutting
                n = (nx_, ny_)
                ng = gc + w
                if ng < gcost.get(n, 1e18):
                    gcost[n] = ng
                    parent[n] = c
                    heapq.heappush(openh, (ng + h(n), ng, n))
        return None, None


def simplify(points: list[tuple[float, float]], grid: Grid) -> list[tuple[float, float]]:
    """Drop intermediate points when the straight segment is collision-free (line of sight)."""
    if len(points) <= 2:
        return points

    def clear(a, b):
        d = math.dist(a, b)
        n = max(2, int(d / (grid.cell * 0.5)))
        for k in range(n + 1):
            t = k / n
            ix, iy = grid.to_cell(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            if grid.blocked[iy, ix]:
                return False
        return True

    out = [points[0]]
    i = 0
    while i < len(points) - 1:
        j = len(points) - 1
        while j > i + 1 and not clear(points[i], points[j]):
            j -= 1
        out.append(points[j])
        i = j
    return out


def route(grid: Grid, x: float, y: float, exits: list[dict]) -> dict:
    """Shortest route from (x, y) to the nearest exit landmark."""
    if not exits:
        return {"path": [], "exit": None, "length_m": None, "error": "no exit known"}
    cells, gi = grid.astar_multi((x, y), [(e["x"], e["y"]) for e in exits])
    if cells is None:
        return {"path": [], "exit": None, "length_m": None, "error": "no path"}
    pts = [grid.to_xy(*c) for c in cells]
    sx, sy = grid.to_cell(x, y)
    if not grid.blocked[sy, sx]:
        pts[0] = (float(x), float(y))
    ex = exits[gi]
    pts.append((float(ex["x"]), float(ex["y"])))
    pts = simplify(pts, grid) if len(pts) > 2 else pts
    length = sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
    return {"path": [[round(p[0], 3), round(p[1], 3)] for p in pts],
            "exit": ex, "length_m": round(length, 2)}


def explored_fraction(grid: Grid, paths: list[list[list[float]]], radius: float = 1.0) -> float:
    """Fraction of free (un-inflated) cells within `radius` of any path point."""
    free = ~grid.raw
    nfree = int(free.sum())
    if nfree == 0:
        return 0.0
    seen = np.zeros_like(free)
    ys, xs = np.mgrid[0:grid.ny, 0:grid.nx]
    cx = (xs + 0.5) * grid.cell
    cy = (ys + 0.5) * grid.cell
    r2 = radius * radius
    pts = [p for path in paths for p in path]
    # thin points to ~0.25 m spacing to keep this cheap
    thin, last = [], None
    for p in pts:
        if last is None or math.dist(p, last) >= 0.25:
            thin.append(p)
            last = p
    for px, py in thin:
        seen |= (cx - px) ** 2 + (cy - py) ** 2 <= r2
    return float((seen & free).sum()) / nfree
