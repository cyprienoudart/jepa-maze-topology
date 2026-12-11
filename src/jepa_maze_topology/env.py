"""Top-down 2D mazes for a point mass: maps, dynamics, rendering and walking distances.

Coordinates: one grid cell is one world unit. A position ``(x, y)`` has ``x`` along the
columns (left to right) and ``y`` along the rows (top to bottom), as in the rendered image,
so the cell at row ``i``, column ``j`` covers ``[j, j + 1) x [i, i + 1)``. Anything outside
the grid counts as a wall.

The agent is an axis-aligned square of half-side ``radius`` for collisions (drawn as a disk).
Its configuration space is the set of positions where that square overlaps no wall cell;
walking distances are shortest paths in that space, on a fine grid of nodes.

A map is any grid of free cells and walls, built from ASCII by :func:`maze_from_ascii`
(``#`` wall, ``.`` free), so new maps (two pillars, ...) only need a new string.

A map can also be periodic (``periodic=True``, square grids only): the grid tiles the plane,
so leaving through the right edge comes back through the left one and the configuration
space is a torus. Positions are then kept in ``[0, width) x [0, height)``, walking distances
wrap around, and the agent crossing an edge is drawn on both sides of the frame. The torus
map has no wall at all; :meth:`Maze.state_coordinates` gives the flat-torus coordinates in
which straight-line distances follow the torus locally.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

# One loop: a 2x2 pillar in the middle of a 6x6 room, corridors two cells wide.
PILLAR_ASCII = """
########
#......#
#......#
#..##..#
#..##..#
#......#
#......#
########
"""

# Two loops: two 2x2 pillars side by side in a 10x6 room, corridors two cells wide everywhere.
TWO_PILLAR_ASCII = """
############
#..........#
#..........#
#..##..##..#
#..##..##..#
#..........#
#..........#
############
"""

# A torus: an 8x8 grid without walls whose opposite edges are glued (periodic map). Same pixel
# scale as the 8x8 maps above (8 pixels per cell in a 64-pixel frame).
TORUS_ASCII = "\n".join(["." * 8] * 8)

# No loop: the same room, with the pillar extended down to the bottom wall (a U corridor).
U_ASCII = """
########
#......#
#......#
#..##..#
#..##..#
#..##..#
#..##..#
########
"""


@dataclass(frozen=True)
class Maze:
    """A grid of cells, ``walls[i, j]`` True where row ``i``, column ``j`` is a wall.

    ``periodic``: the grid tiles the plane (a torus), see the module docstring.
    """

    name: str
    walls: np.ndarray
    periodic: bool = False

    @property
    def height(self) -> int:
        return self.walls.shape[0]

    @property
    def width(self) -> int:
        return self.walls.shape[1]

    @property
    def center(self) -> np.ndarray:
        """Center of the grid; for the pillar map, the center of the pillar."""
        return np.array([self.width / 2, self.height / 2])

    @property
    def period(self) -> np.ndarray:
        """``(width, height)``: the period along x and y of a periodic map."""
        return np.array([self.width, self.height], dtype=float)

    def to_ascii(self) -> str:
        return "\n".join("".join("#" if w else "." for w in row) for row in self.walls)

    def wrap(self, positions: np.ndarray) -> np.ndarray:
        """Positions brought back into the grid on a periodic map; unchanged otherwise."""
        positions = np.asarray(positions, dtype=float)
        return np.mod(positions, self.period) if self.periodic else positions

    def displacement(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """``b - a``, through the shortest way around on a periodic map."""
        d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
        if self.periodic:
            d = np.mod(d + self.period / 2, self.period) - self.period / 2
        return d

    def state_coordinates(self, positions: np.ndarray) -> np.ndarray:
        """Coordinates of the configuration space in which it has its true topology.

        The position itself on an ordinary map; on a periodic map, the flat torus in R^4,
        ``(cos, sin)`` of each axis scaled by ``period / 2 pi``, so that straight-line
        distances match walking distances at short range and wrap around.
        """
        positions = np.asarray(positions, dtype=float)
        if not self.periodic:
            return positions
        r = self.period / (2 * np.pi)
        theta = positions / r
        return np.concatenate([r * np.cos(theta), r * np.sin(theta)], axis=-1)

    def wall_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """True where the point ``(x, y)`` lies in a wall cell or outside the grid.

        On a periodic map, nothing is outside: the point is first wrapped into the grid.
        """
        if self.periodic:
            x, y = np.mod(x, self.width), np.mod(y, self.height)
        col = np.floor(x).astype(int)
        row = np.floor(y).astype(int)
        inside = (col >= 0) & (col < self.width) & (row >= 0) & (row < self.height)
        hit = np.ones(np.shape(x), dtype=bool)
        hit[inside] = self.walls[row[inside], col[inside]]
        return hit

    def collides(self, positions: np.ndarray, radius: float) -> np.ndarray:
        """True where a square of half-side ``radius`` centered at ``positions`` hits a wall.

        ``radius`` < 0.5, so the square spans at most two cells per axis and its four corners
        decide. The right and bottom edges are open, like the cells.
        """
        assert radius < 0.5
        positions = np.asarray(positions, dtype=float)
        x, y = positions[..., 0], positions[..., 1]
        eps = 1e-9
        lo_x, hi_x = x - radius, x + radius - eps
        lo_y, hi_y = y - radius, y + radius - eps
        return (
            self.wall_at(lo_x, lo_y)
            | self.wall_at(hi_x, lo_y)
            | self.wall_at(lo_x, hi_y)
            | self.wall_at(hi_x, hi_y)
        )


def maze_from_ascii(text: str, name: str, periodic: bool = False) -> Maze:
    """Build a maze from rows of ``#`` (wall) and ``.`` (free); blank lines are dropped.

    ``periodic``: opposite edges glued (a torus); the grid must then be square, so that one
    frame shows exactly one period along both axes.
    """
    rows = [line.strip() for line in text.strip("\n").splitlines() if line.strip()]
    if not rows:
        raise ValueError("empty maze")
    if len({len(r) for r in rows}) != 1:
        raise ValueError("maze rows must all have the same length")
    bad = set("".join(rows)) - {"#", "."}
    if bad:
        raise ValueError(f"unknown maze characters: {sorted(bad)}")
    walls = np.array([[c == "#" for c in r] for r in rows], dtype=bool)
    if walls.all():
        raise ValueError("maze has no free cell")
    if periodic and walls.shape[0] != walls.shape[1]:
        raise ValueError(f"a periodic maze must be square, got {walls.shape}")
    return Maze(name=name, walls=walls, periodic=periodic)


MAPS: dict[str, Maze] = {
    "pillar": maze_from_ascii(PILLAR_ASCII, "pillar"),
    "u": maze_from_ascii(U_ASCII, "u"),
    "twopillar": maze_from_ascii(TWO_PILLAR_ASCII, "twopillar"),
    "torus": maze_from_ascii(TORUS_ASCII, "torus", periodic=True),
}


def angle_around(positions: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Angle in ``(-pi, pi]`` of ``positions`` around ``center``.

    Measured with ``atan2(y - cy, x - cx)``: with ``y`` pointing down, it grows clockwise
    on the image. Around the pillar, it is the circular coordinate of the loop; on the
    two-pillar map and the torus it is not a coordinate of any loop.
    """
    d = np.asarray(positions, dtype=float) - center
    return np.arctan2(d[..., 1], d[..., 0])


@dataclass(frozen=True)
class Dynamics:
    """Point mass with inertia: velocity in cells per step, actions in ``[-1, 1]^2``.

    ``v <- damping * v + accel * a``, speed clipped to ``max_speed``, then the move is split
    into ``substeps``; on each substep and each axis, a move that would hit a wall is
    cancelled and that velocity component set to zero (the mass stops against the wall).
    ``max_speed`` < 1 cell per step, so no step can jump over a wall cell. On a periodic
    map, the position is wrapped back into the grid at the end of the step.
    """

    radius: float = 0.25
    accel: float = 0.1
    damping: float = 0.8
    max_speed: float = 0.4
    substeps: int = 4

    def step(
        self, maze: Maze, pos: np.ndarray, vel: np.ndarray, action: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """One step for a batch: ``pos``, ``vel``, ``action`` of shape ``(B, 2)``."""
        assert self.max_speed < 1.0
        vel = self.damping * vel + self.accel * np.clip(action, -1.0, 1.0)
        speed = np.linalg.norm(vel, axis=-1, keepdims=True)
        vel = vel * np.minimum(1.0, self.max_speed / np.maximum(speed, 1e-12))
        pos = pos.copy()
        moving = np.ones_like(vel, dtype=bool)
        delta = vel / self.substeps
        for _ in range(self.substeps):
            for axis in (0, 1):
                trial = pos.copy()
                trial[:, axis] += np.where(moving[:, axis], delta[:, axis], 0.0)
                hit = self.collides(maze, trial)
                pos = np.where(hit[:, None], pos, trial)
                moving[hit, axis] = False
        vel = np.where(moving, vel, 0.0)
        return maze.wrap(pos), vel

    def collides(self, maze: Maze, positions: np.ndarray) -> np.ndarray:
        return maze.collides(positions, self.radius)


def sample_free_positions(
    maze: Maze, radius: float, n: int, rng: np.random.Generator
) -> np.ndarray:
    """``n`` positions uniform over the configuration space (rejection sampling)."""
    out = np.empty((0, 2))
    while len(out) < n:
        cand = rng.uniform((0.0, 0.0), (maze.width, maze.height), size=(4 * n, 2))
        out = np.concatenate([out, cand[~maze.collides(cand, radius)]])
    return out[:n]


def random_actions(
    n: int, steps: int, rng: np.random.Generator, persistence: float = 0.9
) -> np.ndarray:
    """Actions with momentum: an AR(1) process per axis, clipped to ``[-1, 1]``.

    ``a_t = persistence * a_{t-1} + sqrt(1 - persistence^2) * noise``; shape ``(n, steps, 2)``.
    """
    actions = np.empty((n, steps, 2))
    cur = rng.uniform(-1.0, 1.0, size=(n, 2))
    noise_scale = np.sqrt(1.0 - persistence**2)
    for t in range(steps):
        cur = persistence * cur + noise_scale * rng.normal(size=(n, 2))
        actions[:, t] = np.clip(cur, -1.0, 1.0)
    return actions


def simulate(
    maze: Maze,
    dynamics: Dynamics,
    n_traj: int,
    steps: int,
    rng: np.random.Generator,
    persistence: float = 0.9,
) -> dict[str, np.ndarray]:
    """Random trajectories from uniform free starts, at rest.

    Returns ``positions`` and ``velocities`` of shape ``(n_traj, steps + 1, 2)`` and
    ``actions`` of shape ``(n_traj, steps, 2)``; ``actions[:, t]`` takes state ``t`` to ``t + 1``.
    """
    pos = sample_free_positions(maze, dynamics.radius, n_traj, rng)
    vel = np.zeros_like(pos)
    actions = random_actions(n_traj, steps, rng, persistence)
    positions = np.empty((n_traj, steps + 1, 2))
    velocities = np.empty((n_traj, steps + 1, 2))
    positions[:, 0], velocities[:, 0] = pos, vel
    for t in range(steps):
        pos, vel = dynamics.step(maze, pos, vel, actions[:, t])
        positions[:, t + 1], velocities[:, t + 1] = pos, vel
    return {"positions": positions, "velocities": velocities, "actions": actions}


WALL_GRAY = 100
AGENT_GRAY = 255


def render(maze: Maze, positions: np.ndarray, radius: float, size: int = 64) -> np.ndarray:
    """Top-down grayscale frames, ``uint8`` of shape ``positions.shape[:-1] + (size, size)``.

    Free space 0, walls ``WALL_GRAY``, the agent an anti-aliased disk of ``AGENT_GRAY``.
    The map is scaled to fit ``size`` pixels along its longer side. On a periodic map (square,
    so the frame is exactly one period), pixel-to-agent offsets wrap around: an agent crossing
    an edge shows on both sides, and the frame is a continuous function of the position on
    the torus.
    """
    scale = size / max(maze.width, maze.height)
    period_px = maze.period * scale if maze.periodic else None
    centers = (np.arange(size) + 0.5) / scale
    px, py = np.meshgrid(centers, centers)  # px varies along columns, py along rows
    background = np.where(maze.wall_at(px, py), WALL_GRAY, 0).astype(np.float32)
    flat = np.asarray(positions, dtype=np.float32).reshape(-1, 2) * scale
    frames = np.empty((len(flat), size, size), dtype=np.uint8)
    pix = (np.arange(size, dtype=np.float32) + 0.5)[None, :]
    r_px = radius * scale
    for start in range(0, len(flat), 1024):
        chunk = flat[start : start + 1024]
        dx = pix - chunk[:, 0:1]  # (B, size), along columns
        dy = pix - chunk[:, 1:2]  # (B, size), along rows
        if period_px is not None:
            px_x, px_y = (float(p) for p in period_px)
            dx = np.mod(dx + px_x / 2, px_x) - px_x / 2
            dy = np.mod(dy + px_y / 2, px_y) - px_y / 2
        dist = np.sqrt(dy[:, :, None] ** 2 + dx[:, None, :] ** 2)
        alpha = np.clip(r_px + 0.5 - dist, 0.0, 1.0)
        img = background * (1.0 - alpha) + AGENT_GRAY * alpha
        frames[start : start + len(chunk)] = np.rint(img).astype(np.uint8)
    return frames.reshape(np.shape(positions)[:-1] + (size, size))


@dataclass(frozen=True)
class WalkGraph:
    """Walking distances on a fine grid of the configuration space.

    ``nodes`` (M, 2): centers of the fine cells (``resolution`` per cell and per axis) where
    the agent fits; ``dist`` (M, M): shortest-path lengths between them, 8-connected without
    cutting corners, wrapping around the edges of a periodic map. A position is mapped to
    its nearest node.
    """

    nodes: np.ndarray
    dist: np.ndarray
    resolution: int

    def nearest(self, positions: np.ndarray) -> np.ndarray:
        pts = np.asarray(positions, dtype=float)
        _, idx = cKDTree(self.nodes).query(pts.reshape(-1, 2))
        return idx.reshape(pts.shape[:-1])

    def distances(self, a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
        """Walking distances between every position of ``a`` (n, 2) and of ``b`` (m, 2)."""
        ia = self.nearest(a)
        ib = ia if b is None else self.nearest(b)
        return self.dist[np.ix_(ia, ib)]


def build_walk_graph(maze: Maze, radius: float, resolution: int = 4) -> WalkGraph:
    h, w = maze.height * resolution, maze.width * resolution
    cols, rows = np.meshgrid(np.arange(w), np.arange(h))
    centers = np.stack([(cols + 0.5) / resolution, (rows + 0.5) / resolution], axis=-1)
    free = ~maze.collides(centers, radius)
    index = np.full((h, w), -1)
    index[free] = np.arange(free.sum())

    def wrap(r: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (np.mod(r, h), np.mod(c, w)) if maze.periodic else (r, c)

    def is_free(r: np.ndarray, c: np.ndarray) -> np.ndarray:
        r, c = wrap(r, c)
        ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        out = np.zeros(r.shape, dtype=bool)
        out[ok] = free[r[ok], c[ok]]
        return out

    src, dst, length = [], [], []
    fr, fc = np.nonzero(free)
    step = 1.0 / resolution
    for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        nr, nc = fr + dr, fc + dc
        ok = is_free(nr, nc)
        if dr and dc:  # diagonal: both orthogonal neighbours must be free (no corner cutting)
            ok &= is_free(fr + dr, fc) & is_free(fr, fc + dc)
        nr, nc = wrap(nr, nc)
        src.append(index[fr[ok], fc[ok]])
        dst.append(index[nr[ok], nc[ok]])
        length.append(np.full(ok.sum(), step * np.hypot(dr, dc)))
    m = int(free.sum())
    graph = coo_matrix(
        (np.concatenate(length), (np.concatenate(src), np.concatenate(dst))), shape=(m, m)
    ).tocsr()
    dist = dijkstra(graph, directed=False).astype(np.float32)
    return WalkGraph(nodes=centers[free], dist=dist, resolution=resolution)
