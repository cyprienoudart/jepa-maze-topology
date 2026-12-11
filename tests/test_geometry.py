import math

import numpy as np
import pytest

from jepa_maze_topology.geometry import jaggedness, moving_average, participation_ratio


def test_moving_average_window():
    z = np.arange(10, dtype=float)[:, None]
    assert np.allclose(moving_average(z, 3)[:, 0], np.arange(1, 9))
    with pytest.raises(ValueError):
        moving_average(z, 11)
    with pytest.raises(ValueError):
        moving_average(z, 4)


def test_straight_even_path_has_jaggedness_one():
    t = np.linspace(0, 1, 50)[:, None]
    line = np.hstack([t, 2 * t, np.zeros_like(t)])
    assert jaggedness([line]) == pytest.approx(1.0, rel=1e-9)


def test_zigzag_is_jagged_and_scale_free():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 101)[:, None]
    line = np.hstack([t, t])
    noisy = line + 0.05 * rng.standard_normal(line.shape)
    j = jaggedness([noisy, noisy[::-1]])
    assert j > 3
    assert jaggedness(np.stack([10 * noisy, 10 * noisy[::-1]])) == pytest.approx(j)


def test_jaggedness_of_a_still_and_of_an_oscillating_latent():
    assert math.isnan(jaggedness([np.zeros((20, 3))]))
    z = np.zeros((20, 2))
    z[1::2, 0] = 1.0  # steps of 1, while its 9-step average moves by 1/9 per step
    assert jaggedness([z]) == pytest.approx(9.0)


def test_participation_ratio_bounds():
    rng = np.random.default_rng(0)
    iso = rng.standard_normal((20000, 8))
    assert participation_ratio(iso) == pytest.approx(8, rel=0.02)
    line = np.outer(rng.standard_normal(500), rng.standard_normal(8))
    assert participation_ratio(line) == pytest.approx(1.0, rel=1e-6)
    two = np.zeros((1000, 5))
    two[:, :2] = rng.standard_normal((1000, 2)) * np.array([1.0, 1.0])
    assert 1.8 < participation_ratio(two) < 2.0 + 1e-9
    with pytest.raises(ValueError):
        participation_ratio(np.ones((10, 3)))
