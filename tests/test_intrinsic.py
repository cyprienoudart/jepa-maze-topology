import importlib.util
from pathlib import Path

import numpy as np
import pytest

from jepa_maze_topology.analysis import knn_geodesic, normalize_cloud
from jepa_maze_topology.env import PILLAR_ASCII, U_ASCII, angle_around, maze_from_ascii
from jepa_maze_topology.intrinsic import (
    margin,
    pca_sector_test,
    pullback_geodesic,
    pullback_sector_test,
    reading,
    shortcuts,
    walk_scale,
)
from jepa_maze_topology.robustness import sector_test, uniform_positions

ROOT = Path(__file__).resolve().parents[1]


def _ring(name, ascii_map, n=600):
    maze = maze_from_ascii(ascii_map, name)
    pos = uniform_positions(maze, 0.25, n, seed=0, pool=8000)
    return maze, pos, angle_around(pos, maze.center)


def _euclid(pos):
    return np.linalg.norm(pos[:, None] - pos[None], axis=-1)


def test_pullback_of_the_truth_is_the_4_4_distance():
    _, pos, _ = _ring("pillar", PILLAR_ASCII, 300)
    assert np.allclose(pullback_geodesic(pos, pos, 10), knn_geodesic(normalize_cloud(pos), 10))


def test_pullback_keeps_a_zero_length_edge_connected():
    pos = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    z = np.array([[0.0], [0.0], [1.0]])
    assert np.isfinite(pullback_geodesic(z, pos, 1)).all()


def test_pullback_sector_finds_the_pillar_loop_and_rejects_the_u():
    _, pos, ang = _ring("pillar", PILLAR_ASCII)
    res = pullback_sector_test(pos, pos, ang, 10)
    assert res["significant"] and margin(res) > 2
    _, pos, ang = _ring("u", U_ASCII)
    assert not pullback_sector_test(pos, pos, ang, 10)["significant"]


def test_pca_sector_sees_a_ring_hidden_in_a_rotated_higher_dimensional_cloud():
    maze, pos, ang = _ring("pillar", PILLAR_ASCII)
    rng = np.random.default_rng(0)
    z = np.hstack([pos - maze.center, 0.01 * rng.normal(size=(len(pos), 6))])
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    res = pca_sector_test(z @ q, ang, 10, 2)
    assert res["significant"] and margin(res) > 2


def test_a_glued_latent_fails_the_latent_null_keeps_the_pullback_ring_and_reads_glued():
    maze, pos, ang = _ring("pillar", PILLAR_ASCII)
    # fold the left half onto the right: places on both sides of the pillar share a latent
    z = pos - maze.center
    z[:, 0] = np.abs(z[:, 0])
    walk = _euclid(pos)
    tau = 3 * walk_scale(pos, walk)
    cuts = shortcuts(z, walk, (10, 20), tau)
    assert cuts["nn"] > 0.3 and cuts["knn@10"] > 0.3
    assert shortcuts(pos, walk, (10,), tau) == {"nn": 0.0, "knn@10": 0.0}
    latent = sector_test(z, ang, 10)
    pull = pullback_sector_test(z, pos, ang, 10)
    assert not latent["significant"]
    assert reading(latent, pull, cuts) == "glued"


def _test(real, thr):
    return {"real": real, "threshold": thr, "significant": real > thr}


@pytest.mark.parametrize(
    ("latent", "pull", "nn", "knn", "expected"),
    [
        (_test(1.2, 1.0), _test(0.5, 1.0), 0.5, 0.5, "loop"),
        (_test(0.9, 1.0), _test(1.5, 1.0), 0.0, 0.5, "no ring"),
        (_test(0.9, 1.0), _test(3.0, 1.0), 0.02, 0.5, "glued"),
        (_test(0.9, 1.0), _test(3.0, 1.0), 0.0, 0.02, "twisted"),
        (_test(0.9, 1.0), _test(3.0, 1.0), 0.0, 0.0, "unexplained"),
    ],
)
def test_reading_follows_the_fixed_rule(latent, pull, nn, knn, expected):
    assert reading(latent, pull, {"nn": nn, "knn@10": knn}) == expected


@pytest.fixture(scope="module")
def robustness_script():
    spec = importlib.util.spec_from_file_location("rb_s", ROOT / "scripts" / "robustness.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_merge_cells_keeps_the_cells_of_a_larger_grid(robustness_script):
    old = {"pillar": {"uniform": {"250": {"5": {"h1_ratio": 1.0}}, "1000": {"5": {"a": 1}}}}}
    new = {"pillar": {"uniform": {"1000": {"10": {"a": 2}, "5": {"a": 3}}}}}
    merged = robustness_script.merge_cells(old, new)
    assert merged["pillar"]["uniform"]["250"] == {"5": {"h1_ratio": 1.0}}
    assert merged["pillar"]["uniform"]["1000"] == {"5": {"a": 3}, "10": {"a": 2}}


def test_onset_grid_plots_a_grid_without_n_250(robustness_script, tmp_path):
    cells = {"uniform": {"1000": {"0": {"10": {}}}}}
    onsets = {"uniform/1000/0/10": {"h1_ratio": [13, 22], "probe_r2": [6, 6]}}
    rec = {
        "run": "pillar-svreg-nosg-w100-s0",
        "config": {"map": "pillar", "regularizer": "svreg", "stop_grad": False, "seed": 0},
        "checkpoints": [{"step": 0, "cells": cells, "sector": {}}],
        "onsets": onsets,
    }
    path = tmp_path / "grid.png"
    robustness_script.plot_onset_grid([rec], "h1_ratio", "uniform", path)
    assert path.exists()
