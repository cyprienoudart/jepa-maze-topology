"""Drive vs decay (De Melo Costa et al., arXiv 2610.02344) on the maze JEPA.

The theory linearizes the JEPA gradient flow around the collapsed point ``W = W_a = 0`` of a
linear encoder ``W`` (d x N), target encoder ``W_a`` (EMA of ``W``) and predictor ``W_p``
(d x d). With ``Sigma11 = E[x1 x1^T]`` (context view) and ``Sigma_X1 = E[x x1^T]`` (target
view against context view), the decay operator is ``Sigma11 (x) W_p^T W_p`` and the drive
operator ``Sigma_X1^T (x) W_p^T M2``; a mode escapes collapse when its ratio
``mu = gamma / sigma`` exceeds 1 (characteristic equation, Eq. 28:
``lambda^2 + (beta + sigma) lambda + beta sigma (1 - mu) = 0``).

Our views: the context is the current frame ``x_t`` (optionally with pixels hidden, keep
probability ``keep``), the target is the next frame ``x_{t+1}``, both in whitened PCA
coordinates of the frames; the predictor also gets the action (``W_p z + W_b a``). So
``Sigma11 = E[x1_t x1_t^T]`` and ``Sigma_X1 = E[x_{t+1} x1_t^T]``, a lag-one cross-covariance.
There is no target mask (``M2 = I``, ``p_tgt = 1``).

Per-mode ratio used here (absolute-value form, Eq. 51 with the predictor factor of Eq. 31):
``mu_kl = (|c_k| / a_k) * (p_tgt / s_l)`` where ``a_k`` are the eigenvalues of ``Sigma11``,
``c_k = u_k^T Sigma_X1 u_k`` the drive along the same eigenvector ``u_k`` (paired by
eigenvector, not sorted separately: App. A.4), and ``s_l`` the singular values of ``W_p``
(``p_l = s_l^2``, ``|q_l| = p_tgt s_l``). The escape set is ``U = {(k, l): mu_kl > 1}`` and
the rank budget ``r_tight = min(|pi_l U|, |pi_k U|, d, N)`` (Eq. 8). :func:`unstable_count`
counts the unstable eigenvalues of the exact Jacobian (Eq. 3), without the decoupling
assumption, as a check of the factorized count.

:func:`train_linear` integrates the linear JEPA by full-batch gradient descent on the
expected loss (second moments of the data, the pixel mask averaged analytically), the
predictor trained jointly. :func:`conv_mu` estimates the same ratios for the convolutional
JEPA of :mod:`jepa_maze_topology.model` at initialization (head as ``W``, frozen
convolutional features as data, predictor Jacobian as ``W_p``).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import scipy.linalg
import scipy.stats
import torch
from sklearn.decomposition import PCA

from jepa_maze_topology.analysis import rankme
from jepa_maze_topology.data import Dataset
from jepa_maze_topology.train import fixed_set, probe_r2, split_trajectories

# ---------------------------------------------------------------- spectral ratios


def data_factor(sigma11: np.ndarray, sigma_x1: np.ndarray) -> np.ndarray:
    """Data-side ratios ``c_k / a_k``, descending, paired by eigenvector (App. A.4).

    The generalized eigenvalues of ``(sym(Sigma_X1), Sigma11)``: when the two matrices share
    an eigenbasis they are exactly ``c_k / a_k`` along each shared eigenvector, and they stay
    well defined when ``Sigma11`` is degenerate (whitened data: ``Sigma11 = I``), where
    sorting the two spectra separately would pair arbitrary directions.
    """
    sym = 0.5 * (sigma_x1 + sigma_x1.T)
    return np.sort(scipy.linalg.eigh(sym, sigma11, eigvals_only=True))[::-1]


def mu_matrix(
    sigma11: np.ndarray, sigma_x1: np.ndarray, wp: np.ndarray, p_tgt: float = 1.0
) -> np.ndarray:
    """Absolute-value form (Eq. 51, predictor factor of Eq. 31), shape (N, d).

    ``mu_kl = |c_k / a_k| * p_tgt / s_l`` with ``s_l`` the singular values of ``W_p``
    (``p_l = s_l^2``, ``|q_l| = p_tgt s_l``): the form the paper reports, an upper bound on
    the signed form.
    """
    s = np.linalg.svd(wp, compute_uv=False)
    with np.errstate(divide="ignore"):
        pred = np.where(s > 0, p_tgt / s, np.inf)
    return np.abs(data_factor(sigma11, sigma_x1))[:, None] * pred[None, :]


def mu_matrix_signed(
    sigma11: np.ndarray, sigma_x1: np.ndarray, wp: np.ndarray, p_tgt: float = 1.0
) -> np.ndarray:
    """Signed, complex form for a normal predictor (Prop. J.5), shape (N, d).

    With ``W_p`` normal of eigenvalues ``lambda_l``, ``P = W_p^T W_p`` and ``Q = p_tgt W_p^T``
    share its eigenvectors, ``p_l = |lambda_l|^2`` and ``q_l = p_tgt conj(lambda_l)``, so
    ``mu_kl = (c_k / a_k) p_tgt / lambda_l``. Under stop gradient a mode escapes iff
    ``Re mu_kl > 1``, i.e. ``lambda_l`` lies in the disk of diameter ``[0, p_tgt c_k / a_k]``.
    """
    lam = np.linalg.eigvals(wp)
    return data_factor(sigma11, sigma_x1)[:, None] * (p_tgt / lam)[None, :]


def escape_matrix(mu: np.ndarray, beta: float | None = None) -> np.ndarray:
    """Which modes escape, from (possibly complex) ratios ``mu`` (Eq. 28 and Eq. 30).

    Real ``mu``: ``mu > 1``, whatever ``beta``. Complex: with ``gamma = mu sigma``, Eq. 30
    reads ``Re mu + beta sigma (Im mu)^2 / (beta + sigma)^2 > 1``; ``beta = None`` (stop
    gradient, ``beta -> infinity``) leaves ``Re mu > 1``. Only the ratio is known here, not
    ``sigma`` itself, so with finite ``beta`` the imaginary bonus is bounded by its maximum
    ``(Im mu)^2 / 4``: an upper estimate of the escape set.
    """
    mu = np.asarray(mu)
    if not np.iscomplexobj(mu):
        return mu > 1
    if beta is None:
        return mu.real > 1
    return mu.real + 0.25 * mu.imag**2 > 1


def escape_stats(mu: np.ndarray, beta: float | None = None) -> dict:
    """``|U|``, ``r_tight`` (Eq. 8) and quantiles of ``Re mu``; ``mu`` is (N, d)."""
    escape = escape_matrix(mu, beta)
    n_data, n_pred = mu.shape
    re = np.real(mu)
    return {
        "n_escape": int(escape.sum()),
        "r_tight": int(min(escape.any(axis=1).sum(), escape.any(axis=0).sum(), n_data, n_pred)),
        "mu25": float(np.quantile(re, 0.25)),
        "mu50": float(np.median(re)),
        "mu75": float(np.quantile(re, 0.75)),
        "mu_max": float(re.max()),
    }


def jacobian(
    sigma11: np.ndarray,
    sigma_x1: np.ndarray,
    wp: np.ndarray,
    beta: float | None = None,
    p_tgt: float = 1.0,
) -> np.ndarray:
    """Linearized flow at ``W = W_a = 0`` (Eq. 3), on ``vec`` taken column-major.

    ``beta = None`` is the stop-gradient limit (``W_a = W``, no EMA): the operator on
    ``vec(W)`` alone, ``-(Sigma11 (x) P) + (Sigma_X1^T (x) Q)``.
    """
    p = wp.T @ wp
    q = p_tgt * wp.T
    decay = np.kron(sigma11, p)
    drive = np.kron(sigma_x1.T, q)
    if beta is None:
        return drive - decay
    n = decay.shape[0]
    eye = np.eye(n)
    return np.block([[-decay, drive], [beta * eye, -beta * eye]])


def unstable_count(
    sigma11: np.ndarray,
    sigma_x1: np.ndarray,
    wp: np.ndarray,
    beta: float | None = None,
    p_tgt: float = 1.0,
    tol: float = 1e-9,
) -> tuple[int, float]:
    """Eigenvalues of the exact Jacobian with positive real part: count and largest real part."""
    eig = np.linalg.eigvals(jacobian(sigma11, sigma_x1, wp, beta, p_tgt))
    return int((eig.real > tol).sum()), float(eig.real.max())


# ---------------------------------------------------------------- linear JEPA data


@dataclass
class LinearData:
    """Whitened PCA view of one maze dataset, as second moments plus a held-out fixed set.

    ``basis`` (N, P) maps a centered flattened frame in [0, 1] to whitened coordinates.
    Moments over training pairs (frame t, action t, frame t + 1), ``x`` the current frame
    and ``y`` the next one: ``sxx = E[x x^T]`` (identity up to sampling), ``syx = E[y x^T]``,
    ``dxx`` the whitened image of ``diag(E[f f^T])`` (what pixel masking adds), ``sax =
    E[a x^T]``, ``say = E[a y^T]``, ``saa = E[a a^T]``. ``eval_x`` are the whitened clean
    frames of the fixed set of :func:`jepa_maze_topology.train.fixed_set` (held out), with
    their ``positions`` and ``probe_fit`` halves.
    """

    basis: np.ndarray
    mean: np.ndarray
    sxx: np.ndarray
    syx: np.ndarray
    dxx: np.ndarray
    sax: np.ndarray
    say: np.ndarray
    saa: np.ndarray
    eval_x: np.ndarray
    positions: np.ndarray
    probe_fit: np.ndarray

    @property
    def n_components(self) -> int:
        return self.basis.shape[0]


def prepare_linear_data(
    ds: Dataset,
    n_components: int = 32,
    val_fraction: float = 0.2,
    fixed_set_size: int = 1000,
    fixed_set_seed: int = 0,
    pca_samples: int = 4000,
    seed: int = 0,
) -> LinearData:
    """PCA on training frames, whitened, and the moments the linear JEPA needs."""
    n_traj, n_states = ds.frames.shape[:2]
    train_traj, val_traj = split_trajectories(n_traj, val_fraction)
    frames = np.asarray(ds.frames[train_traj], dtype=np.float32).reshape(
        len(train_traj), n_states, -1
    )
    frames /= 255.0
    cur = frames[:, :-1].reshape(-1, frames.shape[-1])
    nxt = frames[:, 1:].reshape(-1, frames.shape[-1])
    act = np.asarray(ds.actions[train_traj], dtype=np.float64).reshape(-1, ds.actions.shape[-1])
    mean = cur.mean(axis=0)
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(cur), size=min(pca_samples, len(cur)), replace=False)
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=seed)
    pca.fit(cur[sample] - mean)
    basis = (pca.components_ / np.sqrt(pca.explained_variance_)[:, None]).astype(np.float64)
    x = (cur - mean) @ basis.T
    y = (nxt - mean) @ basis.T
    n = len(x)
    second = (cur.astype(np.float64) ** 2).mean(axis=0)
    fixed = fixed_set(ds, val_traj, fixed_set_size, fixed_set_seed)
    eval_frames = np.asarray(ds.frames[fixed["traj"], fixed["t"]], dtype=np.float32)
    eval_x = (eval_frames.reshape(len(eval_frames), -1) / 255.0 - mean) @ basis.T
    return LinearData(
        basis=basis,
        mean=mean.astype(np.float64),
        sxx=x.T @ x / n,
        syx=y.T @ x / n,
        dxx=(basis * second) @ basis.T,
        sax=act.T @ x / n,
        say=act.T @ y / n,
        saa=act.T @ act / n,
        eval_x=eval_x,
        positions=fixed["positions"],
        probe_fit=fixed["probe_fit"],
    )


@dataclass
class Views:
    """Second moments of the context view ``x1`` (frame t, pixels kept with ``keep``)."""

    sigma11: np.ndarray  # E[x1 x1^T]
    sigma_x1: np.ndarray  # E[y x1^T]
    sigma_a1: np.ndarray  # E[a x1^T]
    sigma_ay: np.ndarray  # E[a y^T]
    sigma_aa: np.ndarray  # E[a a^T]


def views(data: LinearData, keep: float = 1.0) -> Views:
    """Moments with a Bernoulli(keep) pixel mask on the context frame, in expectation.

    ``x1 = B (m * f - keep * mean)``: ``E[x1 x1^T] = keep^2 Sxx + keep (1 - keep) Dxx``,
    ``E[y x1^T] = keep Syx``, ``E[a x1^T] = keep Sax`` (the mask is independent of the rest).
    """
    if not 0.0 < keep <= 1.0:
        raise ValueError(f"keep must be in (0, 1], got {keep}")
    return Views(
        sigma11=keep**2 * data.sxx + keep * (1 - keep) * data.dxx,
        sigma_x1=keep * data.syx,
        sigma_a1=keep * data.sax,
        sigma_ay=data.say,
        sigma_aa=data.saa,
    )


# ---------------------------------------------------------------- linear JEPA training


@dataclass
class LinearConfig:
    alpha: float = 1.0  # predictor init: W_p = alpha * G / sqrt(d), G standard normal
    keep: float = 1.0  # context pixel keep probability
    latent_dim: int = 32
    encoder_init: float = 1e-2  # W = encoder_init * G / sqrt(N)
    time: float = 200.0  # integration time, in units of lr * steps
    lr_scale: float = 0.25  # lr = lr_scale / (largest decay rate at init), capped at lr_max
    lr_max: float = 0.5
    max_steps: int = 200_000
    n_checkpoints: int = 40
    seed: int = 0


def _init(cfg: LinearConfig, n: int, n_actions: int) -> dict[str, np.ndarray]:
    """``W`` small, ``W_p`` at scale ``alpha``, the action map ``W_b`` at zero.

    ``W_b = 0`` keeps ``W = 0`` a fixed point: a nonzero ``W_b`` would add a constant
    forcing ``W_p^T W_b E[a x1^T]`` to the encoder flow, outside the theory.
    """
    rng = np.random.default_rng(cfg.seed)
    d = cfg.latent_dim
    return {
        "w": cfg.encoder_init * rng.standard_normal((d, n)) / math.sqrt(n),
        "wp": cfg.alpha * rng.standard_normal((d, d)) / math.sqrt(d),
        "wb": np.zeros((d, n_actions)),
    }


def live_probe_r2(z: np.ndarray, data: LinearData, rel: float = 1e-2) -> float:
    """Position probe on the live part of ``z``: directions with singular value >= rel * top.

    A linear probe is blind to scale, so on raw linear embeddings it reads the position as
    well from a decaying (collapsing) encoder as from a growing one; dropping the directions
    already ``rel`` below the top one makes it see collapse.
    """
    zc = z - z.mean(axis=0)
    u, s, _ = np.linalg.svd(zc, full_matrices=False)
    live = s >= rel * s[0]
    return probe_r2(u[:, live] * s[live], data.positions, data.probe_fit)


def train_linear(data: LinearData, cfg: LinearConfig) -> dict:
    """Integrate the linear action-conditioned JEPA; return init theory and checkpoints.

    Gradient descent on ``0.5 E||W_p W x1 + W_b a - sg(W) y||^2`` with exact moments
    (:func:`views`), stop gradient without EMA (``beta -> infinity``; the EMA rate sets the
    escape speed, not which modes escape: Prop. J.7). The learning rate keeps the stiffest
    decay mode stable at init; the step count covers ``cfg.time``.
    Theory at init: ``abs`` (:func:`mu_matrix`), ``signed`` (:func:`mu_matrix_signed`) and
    ``exact`` (:func:`unstable_count`: count and largest real part ``rate``).
    Checkpoint records: ``step``, ``t`` (= lr * step), singular values of ``W``, ``std``,
    ``eff_rank`` and ``probe_r2`` (:func:`live_probe_r2`) of ``Z = W x`` on the fixed set.
    """
    v = views(data, cfg.keep)
    n = data.n_components
    params = _init(cfg, n, v.sigma_aa.shape[0])
    w, wp, wb = params["w"], params["wp"], params["wb"]
    s_max = np.linalg.svd(wp, compute_uv=False)[0]
    a_max = np.linalg.eigvalsh(v.sigma11)[-1]
    lr = min(cfg.lr_max, cfg.lr_scale / (a_max * s_max**2))
    steps = min(cfg.max_steps, int(math.ceil(cfg.time / lr)))
    n_unstable, rate = unstable_count(v.sigma11, v.sigma_x1, wp)
    theory = {
        "abs": escape_stats(mu_matrix(v.sigma11, v.sigma_x1, wp)),
        "signed": escape_stats(mu_matrix_signed(v.sigma11, v.sigma_x1, wp)),
        "exact": {"n_escape": n_unstable, "rate": rate},
        "lr": lr,
        "steps": steps,
    }

    sched = set(np.unique(np.round(np.geomspace(1, steps, cfg.n_checkpoints)).astype(int)).tolist())
    sched.add(0)
    checkpoints = []
    diverged = False

    def record(step: int) -> None:
        z = data.eval_x @ w.T
        sv = np.linalg.svd(z - z.mean(axis=0), compute_uv=False)
        checkpoints.append(
            {
                "step": step,
                "t": step * lr,
                "w_sv": np.linalg.svd(w, compute_uv=False).tolist(),
                "std": float(z.std(axis=0).mean()),
                "eff_rank": rankme(sv),
                "probe_r2": live_probe_r2(z, data),
            }
        )

    s11, sx1, sa1, say, saa = v.sigma11, v.sigma_x1, v.sigma_a1, v.sigma_ay, v.sigma_aa
    for step in range(steps + 1):
        if step in sched:
            record(step)
        if step == steps:
            break
        pw = wp @ w
        r1 = pw @ s11 + wb @ sa1 - w @ sx1  # E[r x1^T], target W under stop gradient
        ra = pw @ sa1.T + wb @ saa - w @ say.T  # E[r a^T]
        w, wp, wb = w - lr * (wp.T @ r1), wp - lr * (r1 @ w.T), wb - lr * ra
        if not np.isfinite(w).all():
            diverged = True
            break
    return {
        "config": asdict(cfg),
        "theory": theory,
        "final_mu": escape_stats(mu_matrix(s11, sx1, wp)),
        "diverged": diverged,
        "checkpoints": checkpoints,
    }


def escaped(result: dict) -> bool:
    """Empirical verdict: the top singular value of ``W`` ends above its initial value."""
    first, last = result["checkpoints"][0], result["checkpoints"][-1]
    return (not result["diverged"]) and last["w_sv"][0] > first["w_sv"][0]


def n_grown(result: dict, factor: float = 1.0) -> list[int]:
    """Per checkpoint, how many singular values of ``W`` exceed ``factor`` x the initial top."""
    top0 = result["checkpoints"][0]["w_sv"][0]
    return [int((np.asarray(c["w_sv"]) > factor * top0).sum()) for c in result["checkpoints"]]


# ---------------------------------------------------------------- convolutional JEPA


@torch.no_grad()
def conv_mu(
    model,
    frames: torch.Tensor,
    actions: torch.Tensor,
    n_components: int = 64,
) -> dict:
    """Drive / decay ratios of the convolutional JEPA at its current weights.

    ``frames`` (B, 2, S, S) are pairs (t, t + 1) and ``actions`` (B, A) the actions between
    them. The encoder head is the linear ``W``; its input, the flattened convolutional
    features, is the data (whitened PCA, ``n_components``); ``W_p`` is the Jacobian of the
    predictor with respect to the latent, averaged over the batch. Same ratio as
    :func:`mu_matrix`. A first-order estimate: the features and the predictor's nonlinearity
    move during training, the theory does not see them.
    """
    enc = model.encoder
    h = enc.conv(frames.reshape(-1, 1, *frames.shape[-2:]).float() / 255.0).flatten(1)
    h = h.reshape(frames.shape[0], 2, -1).double().cpu().numpy()
    cur, nxt = h[:, 0], h[:, 1]
    mean = cur.mean(axis=0)
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=0)
    pca.fit(cur - mean)
    basis = pca.components_ / np.sqrt(pca.explained_variance_)[:, None]
    x = (cur - mean) @ basis.T
    y = (nxt - mean) @ basis.T
    sigma11, sigma_x1 = x.T @ x / len(x), y.T @ x / len(x)

    z = enc(frames[:, 0]).float()
    pred = model.predictor
    with torch.enable_grad():
        zr = z.detach().clone().requires_grad_(True)
        jac = torch.func.vmap(torch.func.jacrev(lambda zz, aa: pred(zz, aa)))(zr, actions.float())
    wp = jac.mean(dim=0).double().cpu().numpy()
    return {
        "abs": escape_stats(mu_matrix(sigma11, sigma_x1, wp)),
        "signed": escape_stats(mu_matrix_signed(sigma11, sigma_x1, wp)),
        "data_factor_max": float(data_factor(sigma11, sigma_x1)[0]),
        "wp_sv": np.linalg.svd(wp, compute_uv=False).tolist(),
    }


# ---------------------------------------------------------------- summaries


def _accuracy(predicted: list[bool], observed: list[bool]) -> float:
    return float(np.mean(np.asarray(predicted) == np.asarray(observed)))


def summarize_linear(results: list[dict]) -> dict:
    """Theory against the runs of a linear grid.

    ``accuracy``: share of runs whose escape (:func:`escaped`) each criterion predicts:
    ``abs`` / ``signed`` (some ``mu > 1``) and ``exact`` (an unstable Jacobian eigenvalue),
    ``exact_in_time`` (the fastest one grows by more than ``e`` within the run's time).
    ``spearman``: rank correlation of the final effective rank with ``r_tight`` (abs,
    signed), the exact count and ``|U|``. ``bound``: share of runs where the number of
    singular values of ``W`` that grew past the initial top (:func:`n_grown`, max over the
    run) is at most ``r_tight``.
    """
    obs = [escaped(r) for r in results]
    th = [r["theory"] for r in results]
    t_end = [r["checkpoints"][-1]["t"] for r in results]
    erank = [r["checkpoints"][-1]["eff_rank"] for r in results]
    grown = [max(n_grown(r)) for r in results]

    def rho(x: list[float]) -> float:
        return float(scipy.stats.spearmanr(erank, x).statistic)

    return {
        "n_runs": len(results),
        "n_escaped": int(sum(obs)),
        "accuracy": {
            "abs": _accuracy([t["abs"]["n_escape"] > 0 for t in th], obs),
            "signed": _accuracy([t["signed"]["n_escape"] > 0 for t in th], obs),
            "exact": _accuracy([t["exact"]["n_escape"] > 0 for t in th], obs),
            "exact_in_time": _accuracy(
                [t["exact"]["rate"] * te > 1 for t, te in zip(th, t_end, strict=True)], obs
            ),
        },
        "spearman_erank": {
            "r_tight_abs": rho([t["abs"]["r_tight"] for t in th]),
            "r_tight_signed": rho([t["signed"]["r_tight"] for t in th]),
            "n_unstable_exact": rho([t["exact"]["n_escape"] for t in th]),
            "n_escape_signed": rho([t["signed"]["n_escape"] for t in th]),
        },
        "bound": {
            "abs": float(
                np.mean([g <= t["abs"]["r_tight"] for g, t in zip(grown, th, strict=True)])
            ),
            "signed": float(
                np.mean([g <= t["signed"]["r_tight"] for g, t in zip(grown, th, strict=True)])
            ),
        },
        "spearman_grown": {
            "r_tight_abs": float(
                scipy.stats.spearmanr(grown, [t["abs"]["r_tight"] for t in th]).statistic
            ),
            "r_tight_signed": float(
                scipy.stats.spearmanr(grown, [t["signed"]["r_tight"] for t in th]).statistic
            ),
        },
    }
