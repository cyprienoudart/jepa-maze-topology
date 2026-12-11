"""Measures of one embedding cloud: scale, rank, linear position, geometry and topology.

Pure functions of one checkpoint (an (n, d) cloud plus the true positions of its points), so
any later analysis (RankMe study, circular coordinates, robustness sweeps) can reuse them:

- :func:`rankme`             RankMe of Garrido et al. 2023, Eq. 1 (exact epsilon)
- :func:`normalize_cloud`    centered, unit root-mean-square radius (scale-free bar lengths)
- :func:`knn_geodesic`       distances along the cloud: shortest paths in the kNN graph
- :func:`distance_spearman`  Spearman between two distance matrices, global and local
- :func:`persistence`        H0 / H1 persistent homology (ripser) of a distance matrix
- :func:`h1_summary`         longest H1 bar, second one, and their ratio
- :func:`bar_count`          how many bars stand out: the position of the widest gap
- :func:`bar_measures`       longest lifetimes and bar count of one dimension of a diagram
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
- ``params``: ``ks`` (list of k), ``n_landmarks``, ``local_radius`` (cells), ``eps``, and
  ``maxdim`` (1 or 2) and ``n_landmarks_h2`` (absent in files written before H2 existed:
  maxdim 1)
- ``thresholds``: ``{measure: threshold}``, the onset thresholds (see :data:`THRESHOLDS`)
- ``truth``: ``{str(k): cloud measures}`` of the true state coordinates (the 2-D position,
  or the flat torus in R^4 on a periodic map), the reference
- ``checkpoints``: list ordered by step of ``{"step", "std", "eff_rank", "rankme",
  "rankme_raw", "probe_r2", "probe_r2_state", "by_k": {str(k): cloud measures}}``;
  ``probe_r2_state`` (the probe of the true state coordinates) is absent before 4.10
- ``onsets``: ``{measure: {"first": step | null, "sustained": step | null}}``; the measures
  depending on k are keyed ``<measure>@k<k>`` (e.g. ``h1_ratio@k10``); bar counts are keyed
  ``h<d>_count>=<j>@k<k>``: the step where at least j bars of dimension d stand out

Cloud measures (:func:`cloud_measures`): ``spearman_global``, ``spearman_local``,
``finite_fraction`` (share of pairs connected in the kNN graph), ``n_components``,
``h1_longest``, ``h1_second``, ``h1_ratio`` (null when there is no H1 bar at all,
``Infinity`` when there is a single one: Python's ``json`` reads it back as ``inf``),
``h0_longest_finite``, ``h1_top`` (the ``N_TOP`` longest H1 lifetimes, descending),
``h1_count`` and ``h1_gap`` (:func:`bar_count` of ``h1_top``); with ``maxdim`` 2, also
``h2_top``, ``h2_count``, ``h2_gap``, from a second ripser call on ``n_landmarks_h2`` landmarks
(H2 costs far more). Bar lengths are in units of the normalized cloud.

Counting bars: a cloud with ``j`` loops shows ``j`` long H1 bars, then a drop to the short
bars of sampling noise; :func:`bar_count` returns the ``j`` before the widest drop among the
``MAX_BARS`` longest bars, or 0 when no drop reaches ``COUNT_GAP``. Relative drops alone also
find "features" among noise bars (a flat region has only tiny H2 bars, yet one may be twice
the next), so a counted bar must also outlive the longest finite H0 bar of the same diagram,
the sampling scale (the largest gap the sample leaves between neighbouring points): a
shorter feature cannot be told from a hole of the sampling. It reads one
pillar as 1, two pillars as 2, the U as 0, and the torus as 2 (H1) and 1 (H2). It is a gap
rule, not a test against a null model.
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
N_LANDMARKS_H2 = 200  # H2 with ripser grows much faster with the number of points
N_TOP = 5  # longest lifetimes kept per dimension
MAX_BARS = 4  # bar_count looks for the widest gap among this many longest bars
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
# Gap between the last bar counted and the next one, the same 2 as the H1 ratio threshold
# (fixed before looking at the 4.10 runs, ClickUp [DECISION] of 4.10).
COUNT_GAP = THRESHOLDS["h1_ratio"]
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


def persistence(
    dist: np.ndarray, n_landmarks: int | None = N_LANDMARKS, maxdim: int = 1
) -> list[np.ndarray]:
    """H0 to H``maxdim`` diagrams (ripser) of a distance matrix.

    With ``n_landmarks``, on that many points chosen by greedy farthest-point permutation in
    the same metric (ripser's ``n_perm``), which keeps the large features at a fraction of
    the cost. Infinite distances are allowed (H0 bars of the extra components never die).
    """
    n = len(dist)
    n_perm = n_landmarks if n_landmarks is not None and n_landmarks < n else None
    return ripser(dist, distance_matrix=True, maxdim=maxdim, n_perm=n_perm)["dgms"]


def lifetimes(dgm: np.ndarray, n: int | None = N_TOP) -> np.ndarray:
    """Finite lifetimes (death - birth) of a diagram, longest first, at most ``n`` of them."""
    life = dgm[:, 1] - dgm[:, 0] if len(dgm) else np.zeros(0)
    life = np.sort(life[np.isfinite(life)])[::-1]
    return life if n is None else life[:n]


def bar_count(
    life: np.ndarray, floor: float = 0.0, gap: float = COUNT_GAP, max_bars: int = MAX_BARS
) -> dict:
    """How many bars stand out: ``j`` before the widest drop ``life[j-1] / life[j]``.

    ``life`` sorted longest first; only the drops after one of the first ``max_bars`` bars
    that live at least ``floor`` are considered, and a missing next bar counts as length 0
    (infinite drop: a single bar is one clean feature). ``count`` is 0 when no bar reaches
    ``floor`` or no drop reaches ``gap``; ``gap`` is the widest drop found (``None`` when
    there is none to look at).
    """
    life = np.asarray(life, dtype=np.float64)
    n = int(min(max_bars, (life >= max(floor, 1e-12)).sum()))
    if n == 0:
        return {"count": 0, "gap": None}
    nxt = np.append(life[1:], 0.0)[:n]
    drops = np.where(nxt > 0, life[:n] / np.where(nxt > 0, nxt, 1.0), math.inf)
    j = int(np.argmax(drops))
    widest = float(drops[j])
    return {"count": j + 1 if widest >= gap else 0, "gap": widest}


def sampling_scale(dgms: list[np.ndarray]) -> float:
    """Longest finite H0 bar: the largest gap the sample leaves between neighbouring points."""
    h0 = dgms[0]
    life = h0[:, 1] - h0[:, 0]
    life = life[np.isfinite(life)]
    return float(life.max()) if len(life) else 0.0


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


def bar_measures(dgms: list[np.ndarray], dim: int) -> dict:
    """``h<dim>_top``, ``h<dim>_count`` and ``h<dim>_gap`` of one dimension of a diagram.

    The floor of :func:`bar_count` is the sampling scale of ``dgms``.
    """
    top = lifetimes(dgms[dim])
    counted = bar_count(top, floor=sampling_scale(dgms))
    return {
        f"h{dim}_top": [float(v) for v in top],
        f"h{dim}_count": counted["count"],
        f"h{dim}_gap": counted["gap"],
    }


def cloud_measures(
    x: np.ndarray,
    walk: np.ndarray,
    k: int,
    n_landmarks: int | None = N_LANDMARKS,
    local_radius: float = LOCAL_RADIUS,
    maxdim: int = 1,
    n_landmarks_h2: int | None = N_LANDMARKS_H2,
) -> dict:
    """Geometry and topology of one cloud ``x`` (n, d) against walking distances (n, n).

    H0 and H1 on ``n_landmarks``; with ``maxdim`` 2, H2 on ``n_landmarks_h2`` (a second
    ripser call, so the H1 measures do not depend on ``maxdim``).
    """
    if maxdim not in (1, 2):
        raise ValueError(f"maxdim must be 1 or 2, got {maxdim}")
    dist = knn_geodesic(normalize_cloud(x), k)
    dgms = persistence(dist, n_landmarks)
    out = {
        **distance_spearman(dist, walk, local_radius),
        "n_components": n_components(dist),
        **h1_summary(dgms),
        **bar_measures(dgms, 1),
    }
    if maxdim == 2:
        out.update(bar_measures(persistence(dist, n_landmarks_h2, maxdim=2), 2))
    return out


def checkpoint_measures(
    embeddings: np.ndarray,
    singular_values: np.ndarray,
    singular_values_raw: np.ndarray,
    probe_r2: float,
    eff_rank: float,
    walk: np.ndarray,
    ks: tuple[int, ...] = KS,
    n_landmarks: int | None = N_LANDMARKS,
    maxdim: int = 1,
    n_landmarks_h2: int | None = N_LANDMARKS_H2,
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
        "by_k": {
            str(k): cloud_measures(
                embeddings, walk, k, n_landmarks, maxdim=maxdim, n_landmarks_h2=n_landmarks_h2
            )
            for k in ks
        },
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
    """Onsets of every thresholded measure of a tracking record (``checkpoints`` list).

    Bar counts (records written since 4.10): ``h1_count>=1`` and ``>=2`` (one loop, then
    two), and ``h2_count>=1`` when the record has H2 (``params["maxdim"]`` 2).
    """
    cps = record["checkpoints"]
    steps = [c["step"] for c in cps]
    out = {}
    for m in ("std", "rankme", "probe_r2", "probe_r2_state"):
        if m not in cps[0]:  # probe_r2_state: written by track.py since 4.10
            continue
        threshold = THRESHOLDS["probe_r2" if m == "probe_r2_state" else m]
        first, sus = onset(steps, [c[m] for c in cps], threshold)
        out[m] = {"first": first, "sustained": sus}
    for k in record["params"]["ks"]:
        for m in K_MEASURES:
            vals = [c["by_k"][str(k)][m] for c in cps]
            first, sus = onset(steps, vals, THRESHOLDS[m])
            out[f"{m}@k{k}"] = {"first": first, "sustained": sus}
        if "h1_count" not in cps[0]["by_k"][str(k)]:  # tracking files written before 4.10
            continue
        counts = [(1, 1), (1, 2)] + ([(2, 1)] if record["params"].get("maxdim", 1) >= 2 else [])
        for dim, j in counts:
            vals = [c["by_k"][str(k)][f"h{dim}_count"] for c in cps]
            first, sus = onset(steps, vals, j)
            out[f"h{dim}_count>={j}@k{k}"] = {"first": first, "sustained": sus}
    return out
