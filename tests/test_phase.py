import numpy as np
import pytest
import torch

from jepa_maze_topology import phase as ph
from jepa_maze_topology.data import generate
from jepa_maze_topology.env import MAPS
from jepa_maze_topology.model import JEPA


def rotation(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def test_data_factor_pairs_by_eigenvector_not_by_sorting():
    # App. A.4: Sigma11 = diag(2, 1), Sigma_X1 = diag(0.5, 1.5), scalar predictor: the paired
    # form has one supercritical mode (1.5 / 1), sorting the spectra separately finds none.
    s11, sx1 = np.diag([2.0, 1.0]), np.diag([0.5, 1.5])
    np.testing.assert_allclose(ph.data_factor(s11, sx1), [1.5, 0.25])
    mu = ph.mu_matrix(s11, sx1, np.array([[1.0]]))
    assert ph.escape_stats(mu)["n_escape"] == 1
    sorted_ratio = np.linalg.svd(sx1, compute_uv=False) / np.linalg.svd(s11, compute_uv=False)
    assert (sorted_ratio <= 1).all()


def test_data_factor_is_basis_free():
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    a, c = np.array([3.0, 2.0, 1.0, 0.5]), np.array([1.5, 2.2, 0.3, 0.45])
    got = ph.data_factor(q @ np.diag(a) @ q.T, q @ np.diag(c) @ q.T)
    np.testing.assert_allclose(got, np.sort(c / a)[::-1])


def test_mu_matrix_known_spectra_and_alpha_scaling():
    s11, sx1 = np.diag([1.0, 2.0]), np.diag([0.9, 1.0])  # ratios 0.9, 0.5
    wp = np.diag([0.5, 2.0])
    mu = ph.mu_matrix(s11, sx1, wp)
    # rows: data modes (0.9, 0.5); columns: singular values descending (2.0, 0.5)
    np.testing.assert_allclose(mu, [[0.45, 1.8], [0.25, 1.0]])
    stats = ph.escape_stats(mu)
    assert stats["n_escape"] == 1 and stats["r_tight"] == 1
    # Eq. 9: mu is inversely proportional to the predictor scale
    np.testing.assert_allclose(ph.mu_matrix(s11, sx1, 3.0 * wp), mu / 3.0)


def test_r_tight_is_min_of_projections():
    mu = np.array(
        [
            [2.0, 2.0, 2.0],
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
        ]
    )
    # three predictor modes escape, all with the same data mode: rank budget 1
    assert ph.escape_stats(mu) == {**ph.escape_stats(mu), "n_escape": 3, "r_tight": 1}


def test_signed_form_matches_exact_jacobian_for_a_normal_predictor():
    # Decoupled data (diagonal) and a normal predictor: the factorized count is exact.
    rng = np.random.default_rng(1)
    s11 = np.diag([1.0, 1.0, 2.0])
    sx1 = np.diag([0.95, 0.6, 1.0])  # ratios 0.95, 0.6, 0.5
    blocks = [0.4 * rotation(0.3), 0.7 * rotation(1.2)]
    wp = np.zeros((4, 4))
    wp[:2, :2], wp[2:, 2:] = blocks
    q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    wp = q @ wp @ q.T  # still normal
    signed = ph.escape_stats(ph.mu_matrix_signed(s11, sx1, wp))
    count, rate = ph.unstable_count(s11, sx1, wp)
    assert count == signed["n_escape"] > 0
    assert rate > 0
    # the absolute-value form overcounts a rotating predictor
    assert ph.escape_stats(ph.mu_matrix(s11, sx1, wp))["n_escape"] >= count


def test_ema_rate_does_not_change_which_modes_escape_for_a_real_drive():
    # Prop. J.7: symmetric predictor, real drive; any beta gives the stop-gradient count.
    rng = np.random.default_rng(2)
    g = rng.standard_normal((3, 3))
    wp = 0.5 * (g + g.T) / 2
    s11, sx1 = np.diag([1.0, 0.8, 1.2]), np.diag([0.9, 0.4, 0.7])
    n_sg, _ = ph.unstable_count(s11, sx1, wp)
    for beta in (0.01, 1.0, 50.0):
        assert ph.unstable_count(s11, sx1, wp, beta=beta)[0] == n_sg


def test_no_drive_no_escape():
    s11 = np.eye(3)
    wp = np.random.default_rng(3).standard_normal((2, 2))
    count, rate = ph.unstable_count(s11, np.zeros((3, 3)), wp)
    assert count == 0 and rate < 0
    assert ph.escape_stats(ph.mu_matrix(s11, np.zeros((3, 3)), wp))["n_escape"] == 0


@pytest.fixture(scope="module")
def linear_data():
    ds = generate(MAPS["pillar"], seed=0, n_traj=20, steps=40)
    return ph.prepare_linear_data(ds, n_components=8, fixed_set_size=200, pca_samples=500)


def test_prepare_linear_data_whitens(linear_data):
    np.testing.assert_allclose(np.diag(linear_data.sxx), 1.0, atol=0.15)
    n = len(linear_data.eval_x)  # held-out frames only: at most fixed_set_size
    assert 0 < n <= 200 and linear_data.eval_x.shape == (n, 8)
    assert linear_data.positions.shape == (n, 2)


def test_views_match_sampled_pixel_masks():
    # small synthetic "frames": check the analytic mask moments against sampling
    rng = np.random.default_rng(4)
    pix = (rng.random((4000, 6)) < 0.3).astype(float)
    nxt = np.roll(pix, 1, axis=0)
    mean = pix.mean(axis=0)
    basis = np.linalg.qr(rng.standard_normal((6, 6)))[0][:3]
    x, y = (pix - mean) @ basis.T, (nxt - mean) @ basis.T
    data = ph.LinearData(
        basis=basis,
        mean=mean,
        sxx=x.T @ x / len(x),
        syx=y.T @ x / len(x),
        dxx=(basis * (pix**2).mean(axis=0)) @ basis.T,
        sax=np.zeros((2, 3)),
        say=np.zeros((2, 3)),
        saa=np.eye(2),
        eval_x=x[:10],
        positions=np.zeros((10, 2)),
        probe_fit=np.arange(10) < 5,
    )
    keep = 0.4
    v = ph.views(data, keep)
    sums11, sums_x1, reps = np.zeros((3, 3)), np.zeros((3, 3)), 30
    for _ in range(reps):
        m = rng.random(pix.shape) < keep
        x1 = (m * pix - keep * mean) @ basis.T
        sums11 += x1.T @ x1 / len(x1)
        sums_x1 += y.T @ x1 / len(x1)
    np.testing.assert_allclose(sums11 / reps, v.sigma11, atol=0.01)
    np.testing.assert_allclose(sums_x1 / reps, v.sigma_x1, atol=0.01)
    with pytest.raises(ValueError):
        ph.views(data, 0.0)


def test_train_linear_escapes_at_small_alpha_and_collapses_at_large(linear_data):
    small = ph.train_linear(linear_data, ph.LinearConfig(alpha=0.3, latent_dim=8, time=60))
    large = ph.train_linear(linear_data, ph.LinearConfig(alpha=20.0, latent_dim=8, time=60))
    assert small["theory"]["exact"]["n_escape"] > 0 and ph.escaped(small)
    # large alpha: either no unstable mode, or one too slow to grow within the run
    t_end = large["checkpoints"][-1]["t"]
    assert large["theory"]["exact"]["rate"] * t_end < 1 and not ph.escaped(large)
    # rank budget: the directions that grew are at most r_tight (Cor. 3.3)
    assert 0 < max(ph.n_grown(small)) <= small["theory"]["signed"]["r_tight"]
    summary = ph.summarize_linear([small, large])
    assert summary["accuracy"]["exact_in_time"] == 1.0 and summary["n_escaped"] == 1


def test_conv_mu_on_a_tiny_jepa():
    torch.manual_seed(0)
    model = JEPA(latent_dim=8, encoder_width=4, predictor_hidden=16, predictor_alpha=0.5)
    frames = torch.randint(0, 256, (40, 2, 64, 64), dtype=torch.uint8)
    out = ph.conv_mu(model, frames, torch.zeros(40, 2), n_components=6)
    assert out["abs"]["n_escape"] >= out["signed"]["n_escape"] >= 0
    assert len(out["wp_sv"]) == 8 and np.isfinite(out["abs"]["mu50"])
