"""Intrinsic topology of the latent: is a loop only twisted in the latent space, or glued? (4.13)

The 4.4 pipeline measures the loop on the kNN graph of the latent cloud. When that loop fails
the sector null of 4.9 while a linear probe reads the position, either the latent still holds
the ring along the manifold and its kNN graph only jumps between folds, or the encoder glues
distinct places. Pure functions reused by ``scripts/intrinsic.py``:

- :func:`pca_sector_test`      the sector null of 4.9 on the projection on the first 2 or 3
  principal components: is the loop in the dominant directions?
- :func:`pullback_geodesic`    shortest paths in the kNN graph of the true state coordinates,
  edges weighted by latent distances (the latent metric pulled back on the true manifold)
- :func:`pullback_sector_test` the sector null of the longest H1 bar of that distance (each
  cut rebuilds its graph): does the latent metric keep the ring along the manifold?
- :func:`walk_scale`           median walking length of the true kNN edges (the sample's
  spacing on foot)
- :func:`shortcuts`            share of the latent kNN edges, and of the latent nearest
  neighbors, that are far on foot
- :func:`reading`              the fixed reading of 4.13: loop, twisted, glued, unexplained
  or no ring

Distances and persistence are those of :mod:`jepa_maze_topology.analysis`; the sector null is
:func:`jepa_maze_topology.robustness.sector_null`.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path
from sklearn.neighbors import kneighbors_graph

from jepa_maze_topology.analysis import N_LANDMARKS, h1_summary, normalize_cloud, persistence
from jepa_maze_topology.robustness import N_SECTORS, SECTOR_WIDTH, reduce, sector_null, sector_test

SHORTCUT_FACTOR = 3.0  # an edge is a shortcut beyond this many times the sample's spacing on foot
SHORTCUT_K = 10  # the spacing is measured on the true 10-NN edges
SHORTCUT_MAX = 0.01  # above this share of shortcuts, the latent kNN jumps between places
MARGIN = 2.0  # a clear loop: at least twice the longest cut
# scipy drops explicit zeros from a sparse graph: a zero-length edge (two points with the
# same latent) would disconnect them instead of joining them.
MIN_EDGE = 1e-12


def pca_sector_test(
    z: np.ndarray,
    angles: np.ndarray,
    k: int,
    n_axes: int,
    n_sectors: int = N_SECTORS,
    width: float = SECTOR_WIDTH,
    n_landmarks: int | None = N_LANDMARKS,
) -> dict:
    """:func:`~jepa_maze_topology.robustness.sector_test` of ``z`` on its first ``n_axes``
    principal components (projected once, on the whole cloud)."""
    return sector_test(reduce(z, n_axes), angles, k, n_sectors, width, n_landmarks)


def pullback_geodesic(z: np.ndarray, state: np.ndarray, k: int) -> np.ndarray:
    """(n, n) shortest paths in the symmetrized kNN graph of ``state``, edge lengths in ``z``.

    ``z`` is normalized as in the 4.4 pipeline; on ``z = state`` this is exactly
    :func:`~jepa_maze_topology.analysis.knn_geodesic` of the normalized state.
    """
    zn = normalize_cloud(z)
    g = kneighbors_graph(np.asarray(state, dtype=np.float64), k, mode="connectivity")
    g = g.maximum(g.T).tocoo()
    w = np.maximum(np.linalg.norm(zn[g.row] - zn[g.col], axis=1), MIN_EDGE)
    graph = coo_matrix((w, (g.row, g.col)), shape=g.shape).tocsr()
    return shortest_path(graph, method="D", directed=False)


def pullback_sector_test(
    z: np.ndarray,
    state: np.ndarray,
    angles: np.ndarray,
    k: int,
    n_sectors: int = N_SECTORS,
    width: float = SECTOR_WIDTH,
    n_landmarks: int | None = N_LANDMARKS,
) -> dict:
    """:func:`~jepa_maze_topology.robustness.sector_null` of the pullback distance.

    Each cut normalizes its own latent cloud and rebuilds the kNN graph of its own states.
    """

    def longest(keep: np.ndarray) -> float:
        dist = pullback_geodesic(z[keep], state[keep], k)
        return h1_summary(persistence(dist, n_landmarks))["h1_longest"]

    return sector_null(longest, angles, n_sectors, width)


def walk_scale(state: np.ndarray, walk: np.ndarray, k: int = SHORTCUT_K) -> float:
    """Median walking length of the edges of the kNN graph of the true ``state``."""
    g = kneighbors_graph(np.asarray(state, dtype=np.float64), k, mode="connectivity").tocoo()
    return float(np.median(walk[g.row, g.col]))


def shortcuts(z: np.ndarray, walk: np.ndarray, ks: tuple[int, ...], tau: float) -> dict:
    """Share of the latent kNN edges (each point to its ``k`` nearest) longer than ``tau``
    on foot, for every ``k`` of ``ks`` (``knn@<k>``), and for the nearest neighbor alone
    (``nn``): a far nearest neighbor is a place closer in the latent than its own neighbors."""
    zn = normalize_cloud(z)
    out = {}
    for k in sorted({1, *ks}):
        g = kneighbors_graph(zn, k, mode="connectivity").tocoo()
        share = float((walk[g.row, g.col] > tau).mean())
        out["nn" if k == 1 else f"knn@{k}"] = share
    return out


def margin(test: dict) -> float:
    """Whole-cloud bar over the longest cut (``inf`` when every cut is empty)."""
    return test["real"] / test["threshold"] if test["threshold"] > 0 else float("inf")


def reading(latent: dict, pullback: dict, cuts: dict) -> str:
    """The fixed reading of 4.13 for one cloud.

    ``latent`` and ``pullback``: sector tests of the latent kNN graph and of the pullback
    distance; ``cuts``: :func:`shortcuts` (``knn@10`` and ``nn`` read). ``loop``: the latent
    kNN graph holds the loop. Otherwise, when the pullback distance holds it clearly
    (significant, margin at least ``MARGIN``): ``glued`` if more than ``SHORTCUT_MAX`` of the
    nearest neighbors are far on foot, ``twisted`` if only the 10-NN edges are, else
    ``unexplained``. ``no ring``: the latent metric does not keep the ring even along the
    true manifold.
    """
    if latent["significant"]:
        return "loop"
    if not (pullback["significant"] and margin(pullback) >= MARGIN):
        return "no ring"
    if cuts["nn"] > SHORTCUT_MAX:
        return "glued"
    if cuts[f"knn@{SHORTCUT_K}"] > SHORTCUT_MAX:
        return "twisted"
    return "unexplained"
