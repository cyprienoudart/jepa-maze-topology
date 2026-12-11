"""Robustness of the topology measures: sampling of the cloud, k, number of points, PCA.

Pure functions reused by ``scripts/robustness.py`` (4.9):

- :func:`trajectory_order`  the held-out states in a nested order that starts with the fixed set
- :func:`maxmin_order`      greedy farthest-point order of a point set (nested: every prefix is
  a maxmin sample)
- :func:`uniform_positions` positions spread evenly over the free space (maxmin of a dense
  uniform pool)
- :func:`reduce`            projection on the first principal components (no z-score)
- :func:`cell_measures`     the 4.4 measures of one cloud for one (k, PCA), plus the probe
- :func:`sector_cut`        the points outside an angular sector around the map center
- :func:`sector_null`       the longest H1 bar of a cloud against the same cloud cut by each
  of a ring of sectors around the map center, for any measure of the bar
- :func:`sector_test`       :func:`sector_null` of the 4.4 pipeline: a loop around the center
  dies in every cut, a non-loop does not
- :func:`relative_threshold` halfway from the initialization to the truth
- :func:`decode_angle`      the circular coordinate of the longest H1 bar (Gardner pipeline of
  4.7), extended to every point and aligned on the true angle around the center

Distances, persistence and bar counts are those of :mod:`jepa_maze_topology.analysis`; the
null test is :func:`jepa_maze_topology.circular.null_test`.
"""

from __future__ import annotations

import math

import numpy as np

from jepa_maze_topology.analysis import (
    N_LANDMARKS,
    cloud_measures,
    h1_summary,
    knn_geodesic,
    normalize_cloud,
    persistence,
)
from jepa_maze_topology.circular import (
    align,
    circular_coordinate,
    extend_coordinate,
    gardner_barcode,
    null_test,
    zscore,
)
from jepa_maze_topology.env import Maze, sample_free_positions
from jepa_maze_topology.train import probe_r2

N_SECTORS = 12
SECTOR_WIDTH = math.radians(30.0)
UNIFORM_POOL = 20000
RELATIVE_FRACTION = 0.5


def trajectory_order(
    val_traj: np.ndarray, n_states: int, fixed_traj: np.ndarray, fixed_t: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """(traj, t) of every held-out state: the fixed set first, then the others, each shuffled.

    The first ``len(fixed_traj)`` states are exactly the fixed set (in a random order), so a
    prefix of that length is the cloud of 4.4; longer prefixes add held-out states drawn
    uniformly, like the fixed set itself.
    """
    rng = np.random.default_rng(seed)
    all_traj = np.repeat(np.asarray(val_traj), n_states)
    all_t = np.tile(np.arange(n_states), len(val_traj))
    in_fixed = np.zeros(len(all_traj), dtype=bool)
    key = {(int(a), int(b)) for a, b in zip(fixed_traj, fixed_t, strict=True)}
    in_fixed[[i for i, (a, b) in enumerate(zip(all_traj, all_t, strict=True)) if (a, b) in key]] = (
        True
    )
    if in_fixed.sum() != len(key):
        raise ValueError("the fixed set is not made of held-out states")
    first = rng.permutation(np.flatnonzero(in_fixed))
    rest = rng.permutation(np.flatnonzero(~in_fixed))
    order = np.concatenate([first, rest])
    return all_traj[order], all_t[order]


def maxmin_order(x: np.ndarray, n: int, start: int = 0) -> np.ndarray:
    """Indices of ``n`` points of ``x`` chosen greedily, each the farthest from those before."""
    x = np.asarray(x, dtype=np.float64)
    n = min(n, len(x))
    out = np.empty(n, dtype=np.int64)
    out[0] = start
    d = np.linalg.norm(x - x[start], axis=1)
    for i in range(1, n):
        out[i] = int(np.argmax(d))
        d = np.minimum(d, np.linalg.norm(x - x[out[i]], axis=1))
    return out


def uniform_positions(
    maze: Maze, radius: float, n: int, seed: int, pool: int = UNIFORM_POOL
) -> np.ndarray:
    """``n`` free positions spread evenly: maxmin order of ``pool`` uniform free positions.

    Distances in :meth:`Maze.state_coordinates` (the position, or the flat torus), so the
    spread follows the true topology of the map. Nested: the first m of them are the maxmin
    sample of size m.
    """
    cand = sample_free_positions(maze, radius, pool, np.random.default_rng(seed))
    return cand[maxmin_order(maze.state_coordinates(cand), n)]


def reduce(x: np.ndarray, n_pca: int | None) -> np.ndarray:
    """The centered cloud projected on its first ``n_pca`` principal components.

    No z-score, so ``None`` (or ``n_pca`` at least the dimension) leaves the cloud as the
    4.4 pipeline sees it (it is centered and scaled there anyway).
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=0)
    if n_pca is None or n_pca >= x.shape[1]:
        return x
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    return x @ vt[:n_pca].T


def cell_measures(
    x: np.ndarray,
    walk: np.ndarray,
    state: np.ndarray,
    fit: np.ndarray,
    k: int,
    n_pca: int | None,
    n_landmarks: int | None = N_LANDMARKS,
) -> dict:
    """:func:`~jepa_maze_topology.analysis.cloud_measures` of the reduced cloud, and the probe.

    ``probe_r2``: linear probe of the true state coordinates ``state`` from the reduced cloud,
    fit on ``fit``, scored on the rest (the same split for every choice).
    """
    xr = reduce(x, n_pca)
    out = cloud_measures(xr, walk, k, n_landmarks)
    out["probe_r2"] = probe_r2(xr, state, fit)
    return out


def sector_cut(angles: np.ndarray, start: float, width: float = SECTOR_WIDTH) -> np.ndarray:
    """True for the points kept: those whose angle is outside ``[start, start + width)``."""
    rel = np.mod(np.asarray(angles, dtype=np.float64) - start, 2 * math.pi)
    return rel >= width


def longest_h1(x: np.ndarray, k: int, n_landmarks: int | None = N_LANDMARKS) -> float:
    """Longest H1 bar of the 4.4 pipeline (normalized cloud, kNN graph distances)."""
    return h1_summary(persistence(knn_geodesic(normalize_cloud(x), k), n_landmarks))["h1_longest"]


def sector_null(
    longest_of,
    angles: np.ndarray,
    n_sectors: int = N_SECTORS,
    width: float = SECTOR_WIDTH,
) -> dict:
    """``longest_of(keep)`` of the whole cloud against the cloud cut by each rotated sector.

    ``longest_of`` maps a boolean mask of the points kept to the longest H1 bar of that
    sub-cloud, measured from scratch (a cut must rebuild its graph: paths through the
    removed sector are gone). A loop around the center dies in every cut, so it is longer
    than every cut (``significant`` of :func:`~jepa_maze_topology.circular.null_test`); a
    bar that does not go around the center survives most cuts. Also ``cut_ratio``: the
    longest cut bar over the whole-cloud bar (near 1 without a loop, small with one).
    """
    angles = np.asarray(angles, dtype=np.float64)
    real = longest_of(np.ones(len(angles), dtype=bool))
    starts = np.arange(n_sectors) * (2 * math.pi / n_sectors)
    cuts = np.array([longest_of(sector_cut(angles, s, width)) for s in starts])
    out = null_test(real, cuts)
    out["cuts"] = [float(c) for c in cuts]
    out["cut_ratio"] = float(cuts.max() / real) if real > 0 else None
    return out


def sector_test(
    x: np.ndarray,
    angles: np.ndarray,
    k: int,
    n_sectors: int = N_SECTORS,
    width: float = SECTOR_WIDTH,
    n_landmarks: int | None = N_LANDMARKS,
) -> dict:
    """:func:`sector_null` of the 4.4 pipeline (kNN graph of the normalized cloud ``x``).

    The cut clouds are normalized on their own: a cut that only removes points leaves the
    scale nearly unchanged.
    """
    return sector_null(lambda keep: longest_h1(x[keep], k, n_landmarks), angles, n_sectors, width)


def relative_threshold(init: float, truth: float, fraction: float = RELATIVE_FRACTION) -> float:
    """``init + fraction * (truth - init)``: a fraction of the way from the random encoder."""
    return float(init + fraction * (truth - init))


# Gardner pipeline of 4.7 scaled to a 1000-point cloud: density sample of 500 points,
# k = 10 % of the cloud for the density, 2/3 of the sample for the -log strength distance.
DECODE = {"n_sample": 500, "k_density": 100, "k_distance": 330, "metric": "euclidean", "n_pca": 6}


def decode_angle(
    x: np.ndarray, angles: np.ndarray, n_perm: int = 200, seed: int = 0, **params
) -> dict | None:
    """Circular coordinate of the longest H1 bar of ``x``, aligned on the true ``angles``.

    The chain of :mod:`jepa_maze_topology.circular` (``DECODE`` parameters unless given):
    Gardner barcode with cocycles, coordinate on the sampled points, extended to all points,
    then :func:`~jepa_maze_topology.circular.align` on every point (``concordance``,
    ``mae_deg``, ...). ``None`` when there is no H1 bar.
    """
    params = {**DECODE, **params}
    g = gardner_barcode(
        x,
        params["n_sample"],
        params["k_density"],
        params["k_distance"],
        params["metric"],
        params["n_pca"],
        cocycles=True,
    )
    dgm = g["ripser"]["dgms"][1]
    if not len(dgm):
        return None
    i = int(np.argmax(dgm[:, 1] - dgm[:, 0]))
    birth, death = dgm[i]
    if not np.isfinite(death):
        return None
    theta, verts = circular_coordinate(g["dist"], birth, death, g["ripser"]["cocycles"][1][i])
    z = zscore(x)
    full = extend_coordinate(z, z[g["sample"][verts]], theta)
    out = align(full, np.asarray(angles, dtype=np.float64), n_perm, np.random.default_rng(seed))
    out["longest"] = g["longest"]
    return out
