"""RankMe as a necessary condition of the position probe (Garrido et al. 2023, arXiv 2210.02885).

RankMe itself is :func:`jepa_maze_topology.analysis.rankme` (Eq. 1-2, epsilon 1e-7); this
module holds the study around it:

- :func:`singular_values`     spectrum of an (n, d) cloud, centered or raw
- :func:`participation_ratio` ``(sum s^2)^2 / sum s^4``, the variance-weighted effective rank
- :func:`variance_rank`       number of principal components holding a share of the variance
- :func:`threshold_rank`      classical numerical rank (Press et al.), the paper's other estimator
- :func:`rank_measures`       every rank definition of one cloud
- :func:`subsample_rankme`    RankMe of random subsets (stability against the sample size)
- :func:`pc_probe_r2`         R^2 of the position probe restricted to the top-k principal axes
- :func:`necessity_envelope`  best R^2 reached below each rank: the "necessary condition" curve
- :func:`min_rank_reaching`   lowest rank among the points reaching a given R^2
- :func:`load_encoder`        the online encoder of a saved checkpoint (``step_<s>.pt``)

Centering: the paper does not say whether Z is centered before the SVD. Here the reference is
the centered cloud (the spectrum of the covariance): the mean adds one direction that carries
no variation, and the linear probe has an intercept, so it never reads the mean. The raw
(uncentered) RankMe is reported next to it.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from jepa_maze_topology.analysis import RANKME_EPS, rankme
from jepa_maze_topology.model import Encoder
from jepa_maze_topology.train import Run, probe_r2

VARIANCE_SHARES = (0.9, 0.99)


def singular_values(x: np.ndarray, center: bool = True) -> np.ndarray:
    """Singular values (descending, float64) of the (n, d) cloud ``x``, centered by default."""
    x = np.asarray(x, dtype=np.float64)
    if center:
        x = x - x.mean(axis=0)
    return np.linalg.svd(x, compute_uv=False)


def participation_ratio(sv: np.ndarray) -> float:
    """``(sum l)^2 / sum l^2`` with ``l = s^2`` the PCA variances; between 1 and len(sv)."""
    lam = np.asarray(sv, dtype=np.float64) ** 2
    if lam.sum() <= 0:
        raise ValueError("participation ratio needs at least one positive singular value")
    return float(lam.sum() ** 2 / (lam**2).sum())


def variance_rank(sv: np.ndarray, share: float) -> int:
    """Smallest number of principal components holding ``share`` of the total variance."""
    lam = np.sort(np.asarray(sv, dtype=np.float64) ** 2)[::-1]
    if lam.sum() <= 0:
        raise ValueError("variance rank needs at least one positive singular value")
    cum = np.cumsum(lam) / lam.sum()
    return int(np.searchsorted(cum, share - 1e-12) + 1)


def threshold_rank(sv: np.ndarray, n: int, d: int, eps: float = RANKME_EPS) -> int:
    """Classical rank of the paper (Sec. 3.1): ``#{s_k > max(n, d) * max(s) * eps}``."""
    s = np.asarray(sv, dtype=np.float64)
    return int((s > max(n, d) * s.max() * eps).sum())


def rank_measures(x: np.ndarray) -> dict:
    """Every rank definition of the cloud ``x`` (n, d).

    ``rankme`` (centered, the reference), ``rankme_raw`` (uncentered), ``rankme_zscore``
    (each dimension divided by its std: RankMe is invariant to a global scale, not to a
    per-dimension one), ``participation_ratio``, ``var_rank90``, ``var_rank99``,
    ``threshold_rank``.
    """
    x = np.asarray(x, dtype=np.float64)
    n, d = x.shape
    sv = singular_values(x)
    std = x.std(axis=0)
    out = {
        "rankme": rankme(sv),
        "rankme_raw": rankme(singular_values(x, center=False)),
        "rankme_zscore": rankme(singular_values(x[:, std > 0] / std[std > 0])),
        "participation_ratio": participation_ratio(sv),
        "threshold_rank": threshold_rank(sv, n, d),
    }
    for share in VARIANCE_SHARES:
        out[f"var_rank{round(share * 100)}"] = variance_rank(sv, share)
    return out


def subsample_rankme(
    x: np.ndarray, sizes: list[int], repeats: int = 5, seed: int = 0
) -> dict[int, list[float]]:
    """RankMe of ``repeats`` random subsets (without replacement) of each size.

    A size at least ``len(x)`` gives the full cloud once.
    """
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    out: dict[int, list[float]] = {}
    for size in sizes:
        if size >= len(x):
            out[len(x)] = [rankme(singular_values(x))]
            continue
        out[size] = [
            rankme(singular_values(x[rng.choice(len(x), size, replace=False)]))
            for _ in range(repeats)
        ]
    return out


def pc_probe_r2(
    x: np.ndarray, positions: np.ndarray, fit: np.ndarray, ks: list[int]
) -> dict[int, float]:
    """R^2 of the position probe fed only the top-k principal axes of the fit half.

    The axes come from the fit half alone (no leak into the scored half); the probe is
    :func:`jepa_maze_topology.train.probe_r2`, the one used during training.
    """
    x = np.asarray(x, dtype=np.float64)
    mean = x[fit].mean(axis=0)
    _, _, vt = np.linalg.svd(x[fit] - mean, full_matrices=False)
    proj = (x - mean) @ vt.T
    return {k: probe_r2(proj[:, :k], positions, fit) for k in ks}


def necessity_envelope(ranks: np.ndarray, r2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sorted ranks and, for each, the best R^2 among the points of rank at most that one.

    If a high rank is necessary, this envelope stays low at low rank and rises with it.
    """
    ranks, r2 = np.asarray(ranks, dtype=np.float64), np.asarray(r2, dtype=np.float64)
    order = np.argsort(ranks, kind="stable")
    return ranks[order], np.maximum.accumulate(r2[order])


def min_rank_reaching(ranks: np.ndarray, r2: np.ndarray, threshold: float) -> float:
    """Lowest rank among the points whose R^2 reaches ``threshold`` (``nan`` if none)."""
    ranks, r2 = np.asarray(ranks, dtype=np.float64), np.asarray(r2, dtype=np.float64)
    ok = r2 >= threshold
    return float(ranks[ok].min()) if ok.any() else math.nan


def load_encoder(run: Run, step: int, image_size: int) -> Encoder:
    """Online encoder of a run's checkpoint ``step`` (``step_<s>.pt``), on the CPU, in eval mode.

    ``image_size`` is the side of the dataset's frames (``Dataset.meta["image_size"]``).
    """
    c = run.meta["config"]
    state = torch.load(run.path / f"step_{step:06d}.pt", map_location="cpu")
    prefix = "encoder."
    encoder = Encoder(c["latent_dim"], image_size, c["encoder_width"])
    encoder.load_state_dict({k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)})
    return encoder.eval()
