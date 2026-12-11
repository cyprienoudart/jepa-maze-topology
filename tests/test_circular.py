import importlib.util
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from jepa_maze_topology.circular import (
    align,
    circular_coordinate,
    circular_correlation,
    density_sample,
    extend_coordinate,
    fuzzy_strengths,
    gardner_barcode,
    null_test,
    preprocess,
    roll_shuffle,
    strength_distance,
    zscore,
)
from jepa_maze_topology.train import Run, TrainConfig, build_model, embed

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "circular.py"

# Small sizes keep the tests fast; same proportions as the analysis.
N, N_SAMPLE, K_DENSITY, K_DISTANCE = 800, 150, 80, 50


def circle_walk(n=N, noise=0.05, dim=8, seed=0):
    """A random walk around a circle (a time series, like a trajectory), embedded in ``dim``
    dimensions by a random rotation, plus noise. Returns the cloud and the true angle."""
    rng = np.random.default_rng(seed)
    t = np.mod(np.cumsum(rng.normal(0.15, 0.1, n)), 2 * np.pi)
    x = np.zeros((n, dim))
    x[:, 0], x[:, 1] = np.cos(t), np.sin(t)
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    return x @ q + noise * rng.normal(size=(n, dim)), t


def shuffled_longest(x, n_shuffles, metric, seed=1):
    rng = np.random.default_rng(seed)
    return [
        gardner_barcode(roll_shuffle(x, rng), N_SAMPLE, K_DENSITY, K_DISTANCE, metric)["longest"]
        for _ in range(n_shuffles)
    ]


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
def test_noisy_circle_bar_is_significant_and_decodes_the_angle(metric):
    x, t = circle_walk()
    g = gardner_barcode(x, N_SAMPLE, K_DENSITY, K_DISTANCE, metric, cocycles=True)
    test = null_test(g["longest"], shuffled_longest(x, 5, metric))
    assert test["significant"]

    dgm = g["ripser"]["dgms"][1]
    i = int(np.argmax(dgm[:, 1] - dgm[:, 0]))
    theta, verts = circular_coordinate(g["dist"], *dgm[i], g["ripser"]["cocycles"][1][i])
    a = align(theta, t[g["sample"]][verts], n_perm=200)
    assert a["concordance"] > 0.95
    assert a["mae_deg"] < 15
    assert a["p_value"] < 0.01

    z = zscore(x)
    ext = align(extend_coordinate(z, z[g["sample"]][verts], theta), t, n_perm=50)
    assert ext["concordance"] > 0.95


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
def test_gaussian_cloud_has_no_significant_bar(metric):
    x = np.random.default_rng(3).normal(size=(N, 8))
    g = gardner_barcode(x, N_SAMPLE, K_DENSITY, K_DISTANCE, metric)
    assert not null_test(g["longest"], shuffled_longest(x, 10, metric))["significant"]


def test_roll_shuffle_keeps_each_column_and_breaks_the_joint():
    x, _ = circle_walk(dim=4)
    y = roll_shuffle(x, np.random.default_rng(0))
    assert np.allclose(np.sort(x, axis=0), np.sort(y, axis=0))
    # each column is a rotation in time of the original one
    for c in range(x.shape[1]):
        s = int(np.argmin([np.abs(np.roll(x[:, c], k) - y[:, c]).sum() for k in range(N)]))
        assert np.allclose(np.roll(x[:, c], s), y[:, c])
    assert not np.allclose(np.corrcoef(x.T), np.corrcoef(y.T), atol=0.05)


def test_fuzzy_strengths_and_distance():
    x = preprocess(np.random.default_rng(0).normal(size=(200, 10)))
    assert x.shape == (200, 6)
    m = fuzzy_strengths(x, 20, "euclidean")
    assert abs(m - m.T).max() < 1e-12
    assert m.data.min() >= 0 and m.data.max() <= 1
    d = strength_distance(x, 20, "euclidean")
    assert np.all(np.diag(d) == 0)
    assert np.isinf(d).any()  # pairs outside every neighbourhood never connect
    s = density_sample(m, 50)
    assert len(np.unique(s)) == 50


def test_preprocess_keeps_constant_dimensions_at_zero():
    x = np.random.default_rng(0).normal(size=(50, 3))
    x[:, 1] = 4.0
    z = preprocess(x, None)
    assert np.all(z[:, 1] == 0) and np.isfinite(z).all()


def test_align_finds_reflection_and_rotation():
    rng = np.random.default_rng(0)
    t = rng.uniform(0, 2 * np.pi, 300)
    a = align(np.mod(-t + 1.0, 2 * np.pi), t, n_perm=100)
    assert a["sign"] == -1
    assert a["concordance"] == pytest.approx(1.0)
    assert a["mae_deg"] == pytest.approx(0.0, abs=1e-6)
    unrelated = align(rng.uniform(0, 2 * np.pi, 300), t, n_perm=200)
    assert unrelated["concordance"] < 0.2
    assert unrelated["p_value"] > 0.01


def test_circular_correlation_bounds():
    rng = np.random.default_rng(0)
    a = rng.vonmises(0.0, 2.0, 500)
    assert circular_correlation(a, a) == pytest.approx(1.0)
    assert circular_correlation(a, -a) == pytest.approx(-1.0)


def test_null_test_criteria():
    t = null_test(3.0, np.array([1.0, 2.0, 2.5]))
    assert t["significant"] and t["p_value"] == pytest.approx(0.25)
    t = null_test(2.0, np.array([1.0, 2.0, 2.5]))
    assert not t["significant"]
    with pytest.raises(ValueError):
        null_test(1.0, np.array([]))


def test_encode_reads_a_checkpoint_back_into_the_trained_model(tmp_path):
    """scripts/circular.py embeds with the model of build_model, every config field included."""
    spec = importlib.util.spec_from_file_location("circular_script", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    cfg = TrainConfig(
        latent_dim=8,
        encoder_width=4,
        predictor_hidden=16,
        predictor_alpha=0.5,
        predictor_residual=True,
        ema_momentum=0.5,
        seed=3,
    )
    # Weights that differ from the config's initialization, as after training.
    trained = build_model(replace(cfg, seed=99), image_size=16).eval()
    torch.save(trained.state_dict(), tmp_path / "step_000005.pt")
    run = Run(tmp_path, {"config": asdict(cfg)}, {}, [5], {})
    frames = np.random.default_rng(0).integers(0, 256, (7, 16, 16), dtype=np.uint8)
    expected = embed(trained, torch.from_numpy(frames)).astype(np.float64)
    assert np.array_equal(script.encode(run, 5, frames), expected)
