"""Significant loops and circular coordinates, after Gardner et al. (Nature 602:123, 2022).

The pipeline of their Methods ("Preprocessing", "Persistent cohomology", "Cohomological
decoding"), as pure functions of one point cloud:

- :func:`preprocess`          z-score every dimension, keep the first principal components
- :func:`fuzzy_strengths`     UMAP fuzzy neighbourhood strengths on k neighbours
  (``m'_ij = exp(-d_ij / sigma_i)``, ``sum_j m'_ij = log2 k``, symmetrized
  ``m + m^T - m * m^T``); no ``rho`` offset (UMAP ``local_connectivity = 0``, as theirs)
- :func:`density_sample`      greedy reduction to the most tight-knit points: each step takes
  the point with the largest summed strength from the points not yet sampled
- :func:`strength_distance`   ``-log`` of the strengths recomputed on the sampled points
- :func:`barcode`             Ripser, Z_47 coefficients, H0 and H1, cocycles on demand
- :func:`gardner_barcode`     the whole chain on one cloud
- :func:`roll_shuffle`        the null: every dimension rolled independently in time by a
  random length between 0 and the length of the sequence (keeps each marginal and its
  autocorrelation, breaks the joint structure)
- :func:`circular_coordinate` de Silva, Morozov and Vejdemo-Johansson (2011): the Z_47
  cocycle of an H1 bar, lifted to integers, smoothed by least squares (scipy ``lsmr``) on
  the Rips complex at birth + 0.99 x lifetime; a value in [0, 2 pi) per sampled point
- :func:`extend_coordinate`   to every point: the mass centre on the circle of the sampled
  coordinates weighted by the dot product of z-scored vectors (their decoding formula)
- :func:`circular_correlation` Jammalamadaka-Sarma correlation
- :func:`align`               best rotation and reflection of a decoded angle onto a true one:
  concordance, circular correlation, mean absolute error and permutation p-values
- :func:`null_test`           a statistic against its shuffles (max, 95th percentile, p-value)

Distances: ``cosine`` as in the article, or ``euclidean`` (both in the PCA space).
"""

from __future__ import annotations

import math

import numpy as np
from ripser import ripser
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import lsmr
from sklearn.neighbors import NearestNeighbors

COEFF = 47
N_PCA = 6
SCALE_FRACTION = 0.99


def preprocess(x: np.ndarray, n_pca: int | None = N_PCA) -> np.ndarray:
    """Z-score every dimension, then project on the first ``n_pca`` principal components.

    A constant dimension carries nothing: it stays at zero instead of dividing by zero. With
    ``n_pca`` at least the dimension (or ``None``), no projection.
    """
    z = zscore(x)
    if n_pca is None or n_pca >= z.shape[1]:
        return z
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    return z @ vt[:n_pca].T


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    std = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(std > 0, std, 1.0)


def _sigmas(dists: np.ndarray, n_iter: int = 64) -> np.ndarray:
    """Per-row bandwidth with ``sum_j exp(-d_ij / sigma_i) = log2(k)`` (bisection, vectorized).

    ``dists`` (n, k) excludes the point itself. A row of zeros (duplicates) gets the floor of
    UMAP, 1e-3 times the mean distance.
    """
    target = math.log2(dists.shape[1])
    lo = np.zeros(len(dists))
    hi = np.full(len(dists), np.inf)
    mid = np.ones(len(dists))
    for _ in range(n_iter):
        total = np.exp(-dists / mid[:, None]).sum(axis=1)
        big = total > target  # sigma too large
        hi = np.where(big, mid, hi)
        lo = np.where(big, lo, mid)
        mid = np.where(np.isinf(hi), mid * 2, (lo + hi) / 2)
    return np.maximum(mid, 1e-3 * dists.mean())


def fuzzy_strengths(x: np.ndarray, k: int, metric: str = "cosine") -> csr_matrix:
    """(n, n) symmetric fuzzy neighbourhood strengths on the ``k`` nearest neighbours."""
    n = len(x)
    k = min(k, n - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric, algorithm="brute").fit(x)
    dist, idx = nn.kneighbors(x)
    # Drop the point itself (first column, distance 0 up to rounding).
    dist, idx = np.maximum(dist[:, 1:], 0.0), idx[:, 1:]
    m = np.exp(-dist / _sigmas(dist)[:, None])
    a = coo_matrix((m.ravel(), (np.repeat(np.arange(n), k), idx.ravel())), shape=(n, n)).tocsr()
    at = a.T.tocsr()
    return (a + at - a.multiply(at)).tocsr()


def density_sample(strengths: csr_matrix, n_sample: int) -> np.ndarray:
    """Indices of ``n_sample`` points chosen greedily, the most tight-knit first.

    Each step takes the remaining point ``i`` with the largest ``sum_{j remaining} m_ji``,
    then removes its row from every remaining score.
    """
    n = strengths.shape[0]
    n_sample = min(n_sample, n)
    score = np.asarray(strengths.sum(axis=0)).ravel()
    left = np.ones(n, dtype=bool)
    out = np.empty(n_sample, dtype=np.int64)
    for s in range(n_sample):
        i = int(np.flatnonzero(left)[np.argmax(score[left])])
        out[s] = i
        left[i] = False
        row = strengths.getrow(i)
        score[row.indices] -= row.data
    return out


def strength_distance(x: np.ndarray, k: int, metric: str = "cosine") -> np.ndarray:
    """(n, n) ``-log`` fuzzy strengths: 0 on the diagonal, ``inf`` beyond the neighbourhoods."""
    m = fuzzy_strengths(x, k, metric).toarray()
    with np.errstate(divide="ignore"):
        d = -np.log(m)
    np.fill_diagonal(d, 0.0)
    return np.maximum(d, 0.0)


def barcode(d: np.ndarray, coeff: int = COEFF, cocycles: bool = False) -> dict:
    """Ripser on a distance matrix that may hold ``inf``: H0 and H1 diagrams (and cocycles).

    The filtration stops at the largest finite distance (pairs outside each other's
    neighbourhoods never connect), so an H1 bar still alive there has no death: it is closed
    at that threshold, its lifetime truncated, and the threshold is returned as ``thresh``.
    """
    thresh = float(d[np.isfinite(d)].max())
    res = ripser(
        d, distance_matrix=True, maxdim=1, coeff=coeff, do_cocycles=cocycles, thresh=thresh
    )
    h1 = res["dgms"][1].copy()
    h1[~np.isfinite(h1[:, 1]), 1] = thresh
    res["dgms"][1] = h1
    res["thresh"] = thresh
    return res


def h1_lifetimes(dgms: list[np.ndarray]) -> np.ndarray:
    """H1 bar lengths, longest first."""
    h1 = dgms[1]
    return np.sort(h1[:, 1] - h1[:, 0])[::-1]


def gardner_barcode(
    x: np.ndarray,
    n_sample: int,
    k_density: int,
    k_distance: int,
    metric: str = "cosine",
    n_pca: int | None = N_PCA,
    cocycles: bool = False,
) -> dict:
    """The whole chain on one (n, d) cloud.

    Returns ``sample`` (indices into ``x``), ``dist`` (the -log strength matrix of the sample),
    ``h1`` (H1 lifetimes, longest first), ``longest`` (0 without any H1 bar), ``thresh``
    (end of the filtration) and, with ``cocycles``, ``ripser`` (the raw output).
    """
    p = preprocess(x, n_pca)
    sample = density_sample(fuzzy_strengths(p, k_density, metric), n_sample)
    dist = strength_distance(p[sample], k_distance, metric)
    res = barcode(dist, cocycles=cocycles)
    h1 = h1_lifetimes(res["dgms"])
    out = {
        "sample": sample,
        "dist": dist,
        "h1": h1,
        "longest": float(h1[0]) if len(h1) else 0.0,
        "thresh": res["thresh"],
    }
    if cocycles:
        out["ripser"] = res
    return out


def roll_shuffle(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Roll every column of a time-ordered (n, d) array by its own random length in [0, n)."""
    n, d = x.shape
    shifts = rng.integers(0, n, d)
    rows = (np.arange(n)[:, None] - shifts[None, :]) % n
    return np.take_along_axis(np.asarray(x), rows, axis=0)


def circular_coordinate(
    dist: np.ndarray,
    birth: float,
    death: float,
    cocycle: np.ndarray,
    coeff: int = COEFF,
    fraction: float = SCALE_FRACTION,
) -> tuple[np.ndarray, np.ndarray]:
    """Circular coordinate in [0, 2 pi) from the Z_p cocycle of one H1 bar.

    On the Rips complex at ``birth + fraction * (death - birth)``: the cocycle values (rows
    ``(i, j, v)`` of Ripser) are lifted to the integers of (-p/2, p/2], then
    ``f = argmin |delta f - z|`` over the edges (``lsmr``), and the coordinate is
    ``2 pi (f mod 1)``. Returns ``(theta, vertices)``: the points that carry at least one
    edge at that scale, and their angles.
    """
    if not np.isfinite(death):
        raise ValueError("an infinite bar has no scale below its death")
    scale = birth + fraction * (death - birth)
    n = len(dist)
    iu, ju = np.triu_indices(n, k=1)
    keep = dist[iu, ju] <= scale
    iu, ju = iu[keep], ju[keep]
    # Cocycle as an antisymmetric function of oriented edges, read on each edge (i < j).
    z = {}
    for a, b, v in np.asarray(cocycle, dtype=np.int64):
        v = v - coeff if v > coeff / 2 else v
        z[(a, b)], z[(b, a)] = v, -v
    values = np.array([z.get((i, j), 0) for i, j in zip(iu, ju, strict=True)], dtype=np.float64)
    vertices = np.unique(np.concatenate([iu, ju]))
    col = np.full(n, -1)
    col[vertices] = np.arange(len(vertices))
    m = len(iu)
    delta = coo_matrix(
        (
            np.concatenate([-np.ones(m), np.ones(m)]),
            (np.concatenate([np.arange(m), np.arange(m)]), np.concatenate([col[iu], col[ju]])),
        ),
        shape=(m, len(vertices)),
    ).tocsr()
    f = lsmr(delta, values)[0]
    return 2 * np.pi * np.mod(f, 1.0), vertices


def extend_coordinate(
    z_all: np.ndarray, z_sampled: np.ndarray, theta_sampled: np.ndarray
) -> np.ndarray:
    """Angle of every point: ``arg sum_j <z, z_j> exp(i theta_j)`` over the sampled points.

    Gardner et al.: each cell's distribution of the sampled coordinates weighted by its
    z-scored activity there, summed with the weights of the vector to decode, and its mass
    centre on the circle. ``z_all`` and ``z_sampled`` are z-scored with the same statistics.
    """
    w = z_all @ z_sampled.T
    return np.mod(np.angle(w @ np.exp(1j * theta_sampled)), 2 * np.pi)


def _circ_mean(a: np.ndarray) -> float:
    return float(np.angle(np.exp(1j * a).mean()))


def circular_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Jammalamadaka-Sarma circular correlation, in [-1, 1]."""
    sa, sb = np.sin(a - _circ_mean(a)), np.sin(b - _circ_mean(b))
    den = math.sqrt(float((sa**2).sum() * (sb**2).sum()))
    return float((sa * sb).sum() / den) if den > 0 else 0.0


def align(
    decoded: np.ndarray,
    truth: np.ndarray,
    n_perm: int = 1000,
    rng: np.random.Generator | None = None,
) -> dict:
    """Best match of ``decoded`` to ``truth`` over rotations and the reflection.

    The coordinate is defined up to a rotation and a reflection. For each sign ``s``,
    the concordance ``R_s = |mean exp(i (truth - s * decoded))|`` is 1 when
    ``decoded = s * truth + c`` and near 0 when they are unrelated; the best rotation is
    the angle of that mean. Returns ``sign`` and ``rotation`` (best ``s``),
    ``concordance`` (``max_s R_s``), ``corr`` (Jammalamadaka-Sarma of ``s * decoded`` and
    ``truth``; rotation-invariant but unstable when both angles cover the whole circle
    evenly, because the circular means then mean little), ``mae_deg`` (mean absolute
    circular error after alignment, in degrees), ``p_value`` (share of ``n_perm``
    permutations of ``truth`` whose concordance reaches the observed one, counting it) and
    ``corr_p_value`` (the same for ``|corr|``).
    """
    rng = rng or np.random.default_rng(0)

    def concordance(t: np.ndarray) -> tuple[float, int, float]:
        best_r, best_s, best_rot = -1.0, 1, 0.0
        for s in (1, -1):
            m = np.exp(1j * (t - s * decoded)).mean()
            if abs(m) > best_r:
                best_r, best_s, best_rot = float(abs(m)), s, float(np.angle(m))
        return best_r, best_s, best_rot

    r, s, rot = concordance(truth)
    err = np.angle(np.exp(1j * (truth - s * decoded - rot)))
    corr = circular_correlation(s * decoded, truth)
    perms = [rng.permutation(truth) for _ in range(n_perm)]
    null_r = np.array([concordance(t)[0] for t in perms])
    null_c = np.array([abs(circular_correlation(decoded, t)) for t in perms])
    return {
        "sign": s,
        "rotation": rot,
        "concordance": r,
        "corr": corr,
        "mae_deg": float(np.degrees(np.abs(err).mean())),
        "p_value": float((1 + (null_r >= r).sum()) / (1 + n_perm)),
        "corr_p_value": float((1 + (null_c >= abs(corr)).sum()) / (1 + n_perm)),
    }


def null_test(real: float, null: np.ndarray) -> dict:
    """Compare one statistic (e.g. the longest H1 bar) to its values on the shuffles.

    Gardner et al.'s criterion: significant when longer than the longest over all shuffles
    (``threshold``); also the 95th percentile (``threshold_p95``) and the permutation
    p-value ``(1 + #{null >= real}) / (1 + n)``.
    """
    null = np.asarray(null, dtype=np.float64)
    if len(null) == 0:
        raise ValueError("a null test needs at least one shuffle")
    thr, p95 = float(null.max()), float(np.percentile(null, 95))
    return {
        "real": float(real),
        "threshold": thr,
        "threshold_p95": p95,
        "significant": bool(real > thr),
        "significant_p95": bool(real > p95),
        "p_value": float((1 + (null >= real).sum()) / (1 + len(null))),
        "n_shuffles": len(null),
    }
