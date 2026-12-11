"""Measures of one embedding cloud: scale, rank, linear position, geometry and topology.

Pure functions of one checkpoint (an (n, d) cloud plus the true positions of its points), so
any later analysis (RankMe study, circular coordinates, robustness sweeps) can reuse them:

- :func:`rankme`             RankMe of Garrido et al. 2023, Eq. 1 (exact epsilon)
- :func:`normalize_cloud`    centered, unit root-mean-square radius (scale-free bar lengths)
- :func:`knn_geodesic`       distances along the cloud: shortest paths in the kNN graph
- :func:`distance_spearman`  Spearman between two distance matrices, global and local
- :func:`persistence`        H0 / H1 persistent homology (ripser) of a distance matrix
- :func:`h1_summary`         longest H1 bar, second one, and their ratio
- :func:`cloud_measures`     all of the above for one cloud and one k
- :func:`checkpoint_measures` the per-checkpoint record written by ``scripts/track.py``
- :func:`onset`              first step where a curve reaches a threshold

Distances "along the cloud" are shortest-path lengths in the symmetrized k-nearest-neighbour
graph whose edges weigh their Euclidean length: in a 32-dimensional latent the straight-line
distance shortcuts the pillar and drowns the loop, the graph distance follows the manifold.
Pairs in different connected components are at infinite distance.

Tracking file (format version 1), one per run, written by ``scripts/track.py`` under
``$JEPA_MAZE_TOPOLOGY_DATA/tracking/<run>.json``:

- ``format_version``, ``run`` (run directory name), ``map``, ``variant``, ``seed``
- ``params``: ``ks`` (list of k), ``n_landmarks``, ``local_radius`` (cells), ``eps``
- ``thresholds``: ``{measure: threshold}``, the onset thresholds (see :data:`THRESHOLDS`)
- ``truth``: ``{str(k): cloud measures}`` of the true 2-D positions, the reference
- ``checkpoints``: list ordered by step of ``{"step", "std", "eff_rank", "rankme",
  "rankme_raw", "probe_r2", "by_k": {str(k): cloud measures}}``
- ``onsets``: ``{measure: {"first": step | null, "sustained": step | null}}``; the measures
  depending on k are keyed ``<measure>@k<k>`` (e.g. ``h1_ratio@k10``)

Cloud measures (:func:`cloud_measures`): ``spearman_global``, ``spearman_local``,
``finite_fraction`` (share of pairs connected in the kNN graph), ``n_components``,
``h1_longest``, ``h1_second``, ``h1_ratio`` (null when there is no H1 bar at all,
``Infinity`` when there is a single one: Python's ``json`` reads it back as ``inf``),
``h0_longest_finite``. Bar lengths are in units of the normalized cloud.
"""

from __future__ import annotations

import math

import numpy as np
from ripser import ripser
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.stats import spearmanr
from sklearn.neighbors import kneighbors_graph

TRACKING_FORMAT_VERSION = 1
RANKME_EPS = 1e-7
KS = (5, 10, 20)
N_LANDMARKS = 400
LOCAL_RADIUS = 1.0  # cells of walking distance

# Onset thresholds, fixed before looking at the training curves (ClickUp [DECISION] of 4.4).
THRESHOLDS = {
    "std": 1e-2,
    "rankme": 4.0,
    "probe_r2": 0.5,
    "spearman_global": 0.5,
    "spearman_local": 0.3,
    "h1_ratio": 2.0,
}
K_MEASURES = ("spearman_global", "spearman_local", "h1_ratio")


def rankme(singular_values: np.ndarray, eps: float = RANKME_EPS) -> float:
    """RankMe, Garrido et al. 2023 Eq. 1: ``exp(-sum p_k log p_k)``, ``p_k = s_k/|s|_1 + eps``.

    Scale-free: a collapsed cloud with a tiny but isotropic spread keeps a high RankMe, so
    always read it next to the scale (std). Bounded by ``len(singular_values)``.
    """
    s = np.asarray(singular_values, dtype=np.float64)
    total = s.sum()
    if total <= 0:
        raise ValueError("RankMe needs at least one positive singular value")
    p = s / total + eps
    return float(math.exp(-(p * np.log(p)).sum()))


def normalize_cloud(x: np.ndarray) -> np.ndarray:
    """Center the cloud and divide by its root-mean-square distance to the center."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=0)
    scale = math.sqrt((x**2).sum(axis=1).mean())
    if scale == 0:
        raise ValueError("cannot normalize a cloud reduced to one point")
    return x / scale


def knn_geodesic(x: np.ndarray, k: int) -> np.ndarray:
    """(n, n) shortest-path lengths in the symmetrized kNN graph (Euclidean edge lengths).

    ``inf`` between points of different connected components.
    """
    g = kneighbors_graph(np.asarray(x, dtype=np.float64), k, mode="distance")
    g = g.maximum(g.T)
    return shortest_path(g, method="D", directed=False)


def n_components(dist: np.ndarray) -> int:
    finite = np.isfinite(dist)
    return int(connected_components(finite, directed=False)[0])


def distance_spearman(
    latent: np.ndarray, walk: np.ndarray, local_radius: float = LOCAL_RADIUS
) -> dict:
    """Spearman correlation between two (n, n) distance matrices, over the pairs i < j.

    ``global``: every pair with a finite latent distance; ``local``: only those whose walking
    distance is at most ``local_radius`` (Ren et al.: is the neighbourhood kept?);
    ``finite_fraction``: share of pairs with a finite latent distance.
    """
    iu = np.triu_indices(len(latent), k=1)
    a, b = latent[iu], walk[iu]
    finite = np.isfinite(a)
    near = finite & (b <= local_radius)
    return {
        "spearman_global": _spearman(a[finite], b[finite]),
        "spearman_local": _spearman(a[near], b[near]),
        "finite_fraction": float(finite.mean()),
    }


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    """Spearman rho, ``None`` when undefined (fewer than 3 pairs, or a constant side)."""
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b).statistic)


def persistence(dist: np.ndarray, n_landmarks: int | None = N_LANDMARKS) -> list[np.ndarray]:
    """H0 and H1 diagrams (ripser) of a distance matrix.

    With ``n_landmarks``, on that many points chosen by greedy farthest-point permutation in
    the same metric (ripser's ``n_perm``), which keeps the large features at a fraction of
    the cost. Infinite distances are allowed (H0 bars of the extra components never die).
    """
    n = len(dist)
    n_perm = n_landmarks if n_landmarks is not None and n_landmarks < n else None
    return ripser(dist, distance_matrix=True, maxdim=1, n_perm=n_perm)["dgms"]


def h1_summary(dgms: list[np.ndarray]) -> dict:
    """Longest and second-longest H1 bars, their ratio, and the longest finite H0 bar.

    A single H1 bar is the cleanest loop there is: its ratio is ``inf``, not undefined.
    The ratio is ``None`` only when there is no H1 bar at all.
    """
    h0, h1 = dgms[0], dgms[1]
    life = np.sort(h1[:, 1] - h1[:, 0])[::-1] if len(h1) else np.zeros(0)
    longest = float(life[0]) if len(life) > 0 else 0.0
    second = float(life[1]) if len(life) > 1 else 0.0
    h0_finite = h0[np.isfinite(h0[:, 1])]
    return {
        "h1_longest": longest,
        "h1_second": second,
        "h1_ratio": None if longest == 0 else (longest / second if second > 0 else math.inf),
        "h0_longest_finite": float((h0_finite[:, 1] - h0_finite[:, 0]).max())
        if len(h0_finite)
        else 0.0,
    }


def cloud_measures(
    x: np.ndarray,
    walk: np.ndarray,
    k: int,
    n_landmarks: int | None = N_LANDMARKS,
    local_radius: float = LOCAL_RADIUS,
) -> dict:
    """Geometry and topology of one cloud ``x`` (n, d) against walking distances (n, n)."""
    dist = knn_geodesic(normalize_cloud(x), k)
    return {
        **distance_spearman(dist, walk, local_radius),
        "n_components": n_components(dist),
        **h1_summary(persistence(dist, n_landmarks)),
    }


def checkpoint_measures(
    embeddings: np.ndarray,
    singular_values: np.ndarray,
    singular_values_raw: np.ndarray,
    probe_r2: float,
    eff_rank: float,
    walk: np.ndarray,
    ks: tuple[int, ...] = KS,
    n_landmarks: int | None = N_LANDMARKS,
) -> dict:
    """The tracking record of one checkpoint (fields of a saved ``step_<s>.npz``).

    ``probe_r2`` and ``eff_rank`` are the values computed at training time (held-out half
    for the probe); ``rankme`` is the exact Eq. 1 on the centered singular values,
    ``rankme_raw`` on the uncentered ones.
    """
    return {
        "std": float(embeddings.std(axis=0).mean()),
        "eff_rank": float(eff_rank),
        "rankme": rankme(singular_values),
        "rankme_raw": rankme(singular_values_raw),
        "probe_r2": float(probe_r2),
        "by_k": {str(k): cloud_measures(embeddings, walk, k, n_landmarks) for k in ks},
    }


def onset(steps: list[int], values: list[float | None], threshold: float, hold: int = 2):
    """First step reaching ``threshold``, and first one that keeps it ``hold`` more checkpoints.

    ``None`` values (e.g. no second H1 bar) never reach it. Returns ``(first, sustained)``,
    each ``None`` when never reached; near the end, sustained asks for the checkpoints left.
    """
    ok = [v is not None and v >= threshold for v in values]
    first = next((s for s, o in zip(steps, ok, strict=True) if o), None)
    sustained = next(
        (s for i, s in enumerate(steps) if all(ok[i : i + hold + 1])),
        None,
    )
    return first, sustained


def run_onsets(record: dict) -> dict:
    """Onsets of every thresholded measure of a tracking record (``checkpoints`` list)."""
    cps = record["checkpoints"]
    steps = [c["step"] for c in cps]
    out = {}
    for m in ("std", "rankme", "probe_r2"):
        first, sus = onset(steps, [c[m] for c in cps], THRESHOLDS[m])
        out[m] = {"first": first, "sustained": sus}
    for k in record["params"]["ks"]:
        for m in K_MEASURES:
            vals = [c["by_k"][str(k)][m] for c in cps]
            first, sus = onset(steps, vals, THRESHOLDS[m])
            out[f"{m}@k{k}"] = {"first": first, "sustained": sus}
    return out
