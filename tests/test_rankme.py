import math

import numpy as np
import pytest
import torch

from jepa_maze_topology.model import JEPA
from jepa_maze_topology.rankme import (
    load_encoder,
    min_rank_reaching,
    necessity_envelope,
    participation_ratio,
    pc_probe_r2,
    rank_measures,
    singular_values,
    subsample_rankme,
    threshold_rank,
    variance_rank,
)
from jepa_maze_topology.train import Run


def known_rank(n=2000, d=32, r=5, seed=0, offset=0.0):
    """An (n, d) cloud of exact rank r with r equal singular values, randomly rotated."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, r)))  # orthonormal columns
    basis, _ = np.linalg.qr(rng.normal(size=(d, d)))
    x = (q - q.mean(axis=0)) @ basis[:, :r].T
    # re-equalize the spectrum after centering
    u, _, vt = np.linalg.svd(x, full_matrices=False)
    x = u[:, :r] @ vt[:r]
    return x + offset * basis[:, -1]


@pytest.mark.parametrize("r", [1, 2, 5, 17, 32])
def test_every_definition_finds_the_rank_of_a_flat_spectrum(r):
    m = rank_measures(known_rank(r=r))
    assert m["rankme"] == pytest.approx(r, rel=1e-3)
    assert m["participation_ratio"] == pytest.approx(r, rel=1e-6)
    assert m["var_rank90"] == math.ceil(0.9 * r)
    assert m["var_rank99"] == math.ceil(0.99 * r)
    assert m["threshold_rank"] == r


def test_rankme_ignores_a_global_scale_but_not_a_per_dimension_one():
    x = np.random.default_rng(1).normal(size=(3000, 8))
    assert rank_measures(1e-5 * x)["rankme"] == pytest.approx(rank_measures(x)["rankme"])
    stretched = x * np.array([100.0, 1, 1, 1, 1, 1, 1, 1])
    m = rank_measures(stretched)
    assert m["rankme"] < 3  # one dimension dominates the spectrum
    assert m["rankme_zscore"] == pytest.approx(8, rel=0.02)  # standardizing restores it


def test_the_mean_adds_one_direction_to_the_raw_spectrum_only():
    m = rank_measures(known_rank(r=3, offset=50.0))
    assert m["rankme"] == pytest.approx(3, rel=1e-3)
    assert m["rankme_raw"] < 3  # the offset direction dominates the uncentered spectrum
    assert len(singular_values(np.zeros((4, 2)) + 1.0, center=False)) == 2


def test_spectrum_helpers_reject_an_empty_spectrum():
    with pytest.raises(ValueError):
        participation_ratio(np.zeros(4))
    with pytest.raises(ValueError):
        variance_rank(np.zeros(4), 0.9)


def test_threshold_rank_counts_singular_values_above_the_paper_threshold():
    sv = np.array([1.0, 1e-3, 1e-9])
    assert threshold_rank(sv, n=1000, d=3) == 2  # threshold 1000 * 1 * 1e-7 = 1e-4


def test_subsample_rankme_converges_to_the_full_cloud():
    x = np.random.default_rng(2).normal(size=(4000, 16))
    out = subsample_rankme(x, [50, 1000, 10_000], repeats=4)
    assert set(out) == {50, 1000, 4000}  # a size past the cloud is the full cloud, once
    assert len(out[50]) == 4 and len(out[4000]) == 1
    full = out[4000][0]
    assert abs(np.mean(out[1000]) - full) < abs(np.mean(out[50]) - full)
    assert np.mean(out[50]) < full  # few samples underestimate the rank


def test_pc_probe_sees_position_only_when_its_axes_are_given():
    rng = np.random.default_rng(3)
    n = 2000
    pos = rng.uniform(0, 6, size=(n, 2))
    noise = 10 * rng.normal(size=(n, 6))  # high-variance directions carrying nothing
    x = np.concatenate([noise, pos], axis=1)
    fit = np.arange(n) < n // 2
    r2 = pc_probe_r2(x, pos, fit, [2, 6, 8])
    assert r2[2] < 0.1  # the two leading axes are noise
    assert r2[8] > 0.99
    lead = np.concatenate([10 * pos, rng.normal(size=(n, 6))], axis=1)
    assert pc_probe_r2(lead, pos, fit, [2])[2] > 0.99


def test_necessity_envelope_is_the_running_best_r2():
    ranks = np.array([10.0, 2.0, 5.0, 30.0])
    r2 = np.array([0.9, 0.1, 0.4, 0.2])
    xs, env = necessity_envelope(ranks, r2)
    assert xs.tolist() == [2.0, 5.0, 10.0, 30.0]
    assert env.tolist() == [0.1, 0.4, 0.9, 0.9]
    assert min_rank_reaching(ranks, r2, 0.5) == 10.0
    assert math.isnan(min_rank_reaching(ranks, r2, 0.95))


def test_load_encoder_restores_the_saved_online_encoder(tmp_path):
    torch.manual_seed(0)
    model = JEPA(latent_dim=8, action_dim=2, image_size=16, encoder_width=4)
    torch.save(model.state_dict(), tmp_path / "step_000005.pt")
    config = {"latent_dim": 8, "encoder_width": 4}
    run = Run(tmp_path, {"config": config}, {}, [5], {})
    encoder = load_encoder(run, 5, image_size=16)
    frames = torch.randint(0, 256, (3, 16, 16), dtype=torch.uint8)
    with torch.no_grad():
        assert torch.equal(encoder(frames), model.encoder(frames))
