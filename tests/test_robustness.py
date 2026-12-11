import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from jepa_maze_topology.env import PILLAR_ASCII, U_ASCII, angle_around, maze_from_ascii
from jepa_maze_topology.robustness import (
    maxmin_order,
    reduce,
    relative_threshold,
    sector_cut,
    sector_test,
    trajectory_order,
    uniform_positions,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "robustness.py"


def test_trajectory_order_starts_with_the_fixed_set_and_covers_every_state():
    val = np.array([5, 6, 7])
    fixed_traj, fixed_t = np.array([5, 6, 7, 7]), np.array([0, 3, 1, 4])
    traj, t = trajectory_order(val, 5, fixed_traj, fixed_t, seed=0)
    assert len(traj) == 15
    assert {(a, b) for a, b in zip(traj[:4], t[:4], strict=True)} == set(
        zip(fixed_traj.tolist(), fixed_t.tolist(), strict=True)
    )
    assert len({(a, b) for a, b in zip(traj, t, strict=True)}) == 15


def test_trajectory_order_refuses_a_fixed_set_outside_the_held_out_states():
    with pytest.raises(ValueError):
        trajectory_order(np.array([5]), 3, np.array([4]), np.array([0]), seed=0)


def test_maxmin_order_is_nested_and_spreads_points():
    rng = np.random.default_rng(0)
    x = rng.uniform(size=(2000, 2))
    order = maxmin_order(x, 50)
    assert len(set(order.tolist())) == 50
    assert np.array_equal(maxmin_order(x, 20), order[:20])

    def min_gap(idx):
        d = np.linalg.norm(x[idx, None] - x[None, idx], axis=-1)
        return d[np.triu_indices(len(idx), 1)].min()

    assert min_gap(order) > 3 * min_gap(np.arange(50))


def test_uniform_positions_are_free_and_cover_the_whole_pillar_ring():
    maze = maze_from_ascii(PILLAR_ASCII, "pillar")
    pos = uniform_positions(maze, 0.25, 300, seed=0, pool=5000)
    assert not maze.collides(pos, 0.25).any()
    hist, _ = np.histogram(angle_around(pos, maze.center), bins=12, range=(-math.pi, math.pi))
    assert hist.min() > 0.5 * hist.mean()


def test_reduce_keeps_the_cloud_without_pca_and_projects_with_it():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(100, 8)) * np.arange(1, 9)
    assert np.allclose(reduce(x, None), x - x.mean(axis=0))
    assert np.allclose(reduce(x, 20), x - x.mean(axis=0))
    y = reduce(x, 3)
    assert y.shape == (100, 3)
    assert np.allclose(y.var(axis=0), np.linalg.svd(x - x.mean(0), compute_uv=False)[:3] ** 2 / 100)


def test_sector_cut_removes_exactly_the_sector_across_the_branch_cut():
    angles = np.radians(np.array([-179.0, 170.0, 0.0, 10.0, 90.0]))
    keep = sector_cut(angles, np.radians(165.0), np.radians(30.0))
    assert keep.tolist() == [False, False, True, True, True]


def test_relative_threshold_is_halfway_from_init_to_truth():
    assert relative_threshold(0.78, 0.94) == pytest.approx(0.86)


def _ring(maze, n=600):
    pos = uniform_positions(maze, 0.25, n, seed=0, pool=8000)
    return pos, angle_around(pos, maze.center)


def test_sector_test_finds_the_pillar_loop_and_rejects_the_u():
    pillar = maze_from_ascii(PILLAR_ASCII, "pillar")
    pos, ang = _ring(pillar)
    res = sector_test(pos, ang, k=10)
    assert res["significant"]
    assert res["cut_ratio"] < 0.5
    u = maze_from_ascii(U_ASCII, "u")
    pos, ang = _ring(u)
    assert not sector_test(pos, ang, k=10)["significant"]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("robustness_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(onsets):
    cells = {"uniform": {"250": {"0": {"10": {}}}}}
    return {
        "run": "pillar-none-s0",
        "config": {"map": "pillar", "regularizer": "none", "stop_grad": True, "seed": 0},
        "checkpoints": [{"step": 0, "cells": cells, "sector": {}}],
        "onsets": onsets,
    }


def test_order_summary_counts_loops_before_and_after_the_probe(script):
    rec = _record(
        {
            "a": {"h1_ratio": [5, 10], "probe_r2": [1, 2]},  # after
            "b": {"h1_ratio": [1, 1], "probe_r2": [3, 4]},  # before
            "c": {"h1_ratio": [None, None], "probe_r2": [1, 2]},  # no loop
            "d": {"h1_ratio": [2, 2], "probe_r2": [None, None]},  # before (probe never)
            "e": {"h1_ratio": [2, 3], "probe_r2": [3, 3]},  # same step
        }
    )
    o = script.order_summary([rec])["pillar-none-s0"]
    assert o == {
        "cells": 5,
        "loop_held": 4,
        "loop_before_probe": 2,
        "loop_same_step": 1,
        "loop_after_probe": 1,
    }


def test_run_onsets_uses_the_relative_local_threshold(script):
    def cell(local, ratio, probe):
        return {
            "spearman_global": 0.9,
            "spearman_local": local,
            "h1_ratio": ratio,
            "h1_count": 1 if ratio >= 2 else 0,
            "probe_r2": probe,
        }

    locals_ = [0.8, 0.5, 0.85, 0.9, 0.91, 0.92]
    cps = [
        {"step": s, "cells": {"traj": {"250": {"0": {"10": cell(v, 1.0 + s / 10, 0.6)}}}}}
        for s, v in zip(range(0, 60, 10), locals_, strict=True)
    ]
    truth = {"traj": {"250": {"10": {"spearman_local": 1.0}}}}
    o = script.run_onsets(cps, truth)["traj/250/0/10"]
    assert o["spearman_local_threshold"] == pytest.approx(0.9)
    assert o["spearman_local_rel"] == [30, 30]
    assert o["h1_ratio"] == [10, 10]
    assert o["probe_r2"] == [0, 0]


def test_decode_angle_recovers_the_angle_around_the_pillar():
    from jepa_maze_topology.robustness import decode_angle

    pillar = maze_from_ascii(PILLAR_ASCII, "pillar")
    pos, ang = _ring(pillar, 600)
    res = decode_angle(pos, ang, n_perm=20, n_sample=300, k_density=60, k_distance=200)
    assert res["concordance"] > 0.95
    assert res["mae_deg"] < 15
