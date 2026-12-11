"""Geometry measures of Ren et al. (arXiv 2611.35007) not already in :mod:`.analysis`.

The Spearman correlation between latent and walking distances, global and local, is
:func:`jepa_maze_topology.analysis.distance_spearman`; this module adds:

- :func:`jaggedness`           J of Eq. 4 on latent trajectories (1 = smooth path)
- :func:`participation_ratio`  PR of Eq. 5, the number of latent directions in use
- :func:`moving_average`       the temporal smoothing J compares against

J is scale-free (a ratio of two path lengths in the same latent), so it compares models of
different latent scales; PR is scale-free too.
"""

from __future__ import annotations

import numpy as np

JAGGEDNESS_WINDOW = 9


def moving_average(z: np.ndarray, window: int = JAGGEDNESS_WINDOW) -> np.ndarray:
    """(T, D) -> (T - window + 1, D): centered mean over ``window`` (odd) consecutive steps.

    Row ``i`` is the average of steps ``i .. i + window - 1``, centered on step
    ``i + (window - 1) // 2``.
    """
    z = np.asarray(z, dtype=np.float64)
    if window < 1 or window > len(z) or window % 2 == 0:
        raise ValueError(f"window {window} must be odd and in [1, {len(z)}]")
    c = np.cumsum(np.vstack([np.zeros((1, z.shape[1])), z]), axis=0)
    return (c[window:] - c[:-window]) / window


def _path_length(z: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(z, axis=0), axis=1).sum())


def jaggedness(trajectories, window: int = JAGGEDNESS_WINDOW) -> float:
    """Eq. 4: ``sum ||z_{t+1} - z_t|| / sum ||zbar_{t+1} - zbar_t||`` over all trajectories.

    ``trajectories``: an iterable of (T, D) latent paths (or an (N, T, D) array), ``zbar``
    their centered moving average over ``window`` steps. Both sums run over the same steps
    (those where the centered average exists), so a straight, evenly moving path has J = 1
    exactly; the more the latent zigzags around its smoothed path, the larger J. ``inf``
    when the smoothed path does not move but the latent does, ``nan`` when nothing moves.
    """
    half = (window - 1) // 2
    raw = smooth = 0.0
    for z in trajectories:
        z = np.asarray(z, dtype=np.float64)
        raw += _path_length(z[half : len(z) - half])
        smooth += _path_length(moving_average(z, window))
    if smooth == 0:
        return float("inf") if raw > 0 else float("nan")
    return raw / smooth


def participation_ratio(z: np.ndarray) -> float:
    """Eq. 5: ``(sum lambda_i)^2 / sum lambda_i^2`` of the covariance eigenvalues of (n, d) ``z``.

    Between 1 (one direction carries all the variance) and d (isotropic).
    """
    z = np.asarray(z, dtype=np.float64)
    s = np.linalg.svd(z - z.mean(axis=0), compute_uv=False)
    lam = s**2
    if lam.sum() == 0:
        raise ValueError("participation ratio of a cloud reduced to one point")
    return float(lam.sum() ** 2 / (lam**2).sum())
