import math

import numpy as np
import pytest

from jepa_maze_topology.analysis import (
    bar_count,
    bar_measures,
    cloud_measures,
    distance_spearman,
    h1_summary,
    knn_geodesic,
    n_components,
    normalize_cloud,
    onset,
    persistence,
    rankme,
    run_onsets,
)


def noisy_circle(n=300, noise=0.05, dim=8, seed=0):
    """A circle of radius 1 embedded in ``dim`` dimensions by a random rotation, plus noise."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 2 * np.pi, n)
    x = np.zeros((n, dim))
    x[:, 0], x[:, 1] = np.cos(t), np.sin(t)
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    return x @ q + noise * rng.normal(size=(n, dim)), t


def noisy_segment(n=300, noise=0.05, dim=8, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.uniform(0, 2 * np.pi, n)
    x = np.zeros((n, dim))
    x[:, 0] = s
    return x + noise * rng.normal(size=(n, dim)), s


@pytest.mark.parametrize("k", [5, 10, 20])
def test_noisy_circle_has_one_clear_h1_bar(k):
    x, _ = noisy_circle()
    s = h1_summary(persistence(knn_geodesic(normalize_cloud(x), k), n_landmarks=200))
    assert s["h1_ratio"] > 5
    assert s["h1_longest"] > 1.0  # a loop of length ~2 pi in normalized units


@pytest.mark.parametrize("k", [5, 10, 20])
def test_noisy_segment_has_no_h1_bar(k):
    x, _ = noisy_segment()
    s = h1_summary(persistence(knn_geodesic(normalize_cloud(x), k), n_landmarks=200))
    assert s["h1_longest"] < 0.1


def test_single_h1_bar_is_a_clean_loop():
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    circle = np.stack([np.cos(t), np.sin(t)], axis=1)
    s = h1_summary(persistence(knn_geodesic(normalize_cloud(circle), 5), n_landmarks=None))
    assert s["h1_second"] == 0.0 and s["h1_longest"] > 1.0
    assert s["h1_ratio"] == math.inf
    assert onset([0, 1, 2], [1.0, s["h1_ratio"], s["h1_ratio"]], 2.0) == (1, 1)


def test_no_h1_bar_has_no_ratio():
    assert h1_summary([np.zeros((1, 2)), np.zeros((0, 2))])["h1_ratio"] is None


def test_rankme_matches_eq1():
    assert rankme(np.ones(32)) == pytest.approx(32, rel=1e-5)
    one = rankme(np.array([1.0, 0, 0, 0]))
    assert one == pytest.approx(1.0, abs=1e-4)
    s = np.array([3.0, 1.0])
    p = s / s.sum() + 1e-7
    assert rankme(s) == pytest.approx(math.exp(-(p * np.log(p)).sum()))
    assert rankme(s * 1e-6) == pytest.approx(rankme(s), rel=1e-6)  # scale-free
    with pytest.raises(ValueError):
        rankme(np.zeros(3))


def test_normalize_cloud_is_scale_free():
    x, _ = noisy_circle()
    a, b = normalize_cloud(x), normalize_cloud(1e-4 * x + 7)
    np.testing.assert_allclose(a, b, atol=1e-9)
    assert np.sqrt((a**2).sum(axis=1).mean()) == pytest.approx(1.0)


def test_geodesic_follows_the_circle_and_spearman():
    x, t = noisy_circle(noise=0.0)
    d = knn_geodesic(normalize_cloud(x), 10)
    dt = np.abs(t[:, None] - t[None, :])
    arc = np.minimum(dt, 2 * np.pi - dt)
    s = distance_spearman(d, arc, local_radius=0.3)
    assert s["spearman_global"] > 0.99
    assert s["spearman_local"] > 0.9
    assert s["finite_fraction"] == 1.0


def test_disconnected_clusters_are_infinite_and_excluded():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(size=(40, 3)), 100 + rng.normal(size=(40, 3))])
    d = knn_geodesic(x, 5)
    assert n_components(d) == 2
    assert np.isinf(d[0, -1])
    walk = np.abs(x[:, None, 0] - x[None, :, 0])
    s = distance_spearman(d, walk, local_radius=1.0)
    assert s["finite_fraction"] == pytest.approx(2 * 40 * 39 / 2 / (80 * 79 / 2))
    m = cloud_measures(x, walk, 5, n_landmarks=None)
    assert m["n_components"] == 2


def test_onset_first_and_sustained():
    steps = [0, 1, 2, 3, 4, 5]
    vals = [0.1, 0.6, 0.2, 0.6, 0.7, 0.8]
    assert onset(steps, vals, 0.5) == (1, 3)
    assert onset(steps, [None, 0.1, None, 0.2, 0.3, 0.4], 0.5) == (None, None)
    assert onset(steps, [0, 0, 0, 0, 0, 0.9], 0.5) == (5, 5)  # end: only what is left


def test_run_onsets_keys():
    cps = [
        {
            "step": s,
            "std": v,
            "rankme": 10 * v,
            "probe_r2": v,
            "by_k": {"5": {"spearman_global": v, "spearman_local": v, "h1_ratio": 4 * v}},
        }
        for s, v in [(0, 0.0), (10, 1.0), (100, 1.0), (1000, 1.0)]
    ]
    out = run_onsets({"params": {"ks": [5]}, "checkpoints": cps})
    assert set(out) == {"std", "rankme", "probe_r2"} | {
        f"{m}@k5" for m in ("spearman_global", "spearman_local", "h1_ratio")
    }
    assert out["h1_ratio@k5"] == {"first": 10, "sustained": 10}


def test_bar_count_reads_the_widest_drop():
    assert bar_count([3.2, 3.1, 0.4, 0.35, 0.3])["count"] == 2  # two pillars
    assert bar_count([3.2, 0.5, 0.45, 0.4, 0.3])["count"] == 1  # one pillar
    assert bar_count([2.2, 2.1, 1.6, 1.5, 1.4])["count"] == 0  # no drop of 2
    # Nothing after the last bar is an infinite drop: the floor keeps noise bars out of it.
    assert bar_count([3.2, 0.5, 0.45])["count"] == 3
    assert bar_count([3.2, 0.5, 0.45], floor=0.6)["count"] == 1
    assert bar_count([1.0])["count"] == 1  # a single bar: infinite drop
    assert bar_count([]) == {"count": 0, "gap": None}
    # Noise bars of a flat region: a relative drop, but nothing above the sampling floor.
    assert bar_count([0.4, 0.19, 0.15, 0.14, 0.13])["count"] == 1
    assert bar_count([0.4, 0.19, 0.15, 0.14, 0.13], floor=1.0) == {"count": 0, "gap": None}
    # The widest drop is only looked for among the bars above the floor.
    assert bar_count([1.5, 0.27, 0.25, 0.01], floor=1.0)["count"] == 1


def flat_torus(n=800, seed=0):
    """Uniform points of the flat torus [0, 2 pi)^2, as (cos, sin, cos, sin) in R^4."""
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(0, 2 * np.pi, (2, n))
    return np.stack([np.cos(a), np.sin(a), np.cos(b), np.sin(b)], axis=1)


def test_bar_counts_of_circle_segment_and_torus():
    circle, _ = noisy_circle()
    dgms = persistence(knn_geodesic(normalize_cloud(circle), 10), n_landmarks=200)
    assert bar_measures(dgms, 1)["h1_count"] == 1
    segment, _ = noisy_segment()
    dgms = persistence(knn_geodesic(normalize_cloud(segment), 10), n_landmarks=200)
    assert bar_measures(dgms, 1)["h1_count"] == 0
    walk = np.zeros((800, 800))  # unused by the bars
    torus = cloud_measures(flat_torus(), walk, 10, n_landmarks=300, maxdim=2, n_landmarks_h2=150)
    assert (torus["h1_count"], torus["h2_count"]) == (2, 1)
    assert len(torus["h1_top"]) == 5 and torus["h1_top"] == sorted(torus["h1_top"])[::-1]
    with pytest.raises(ValueError):
        cloud_measures(flat_torus(50), np.zeros((50, 50)), 5, maxdim=3)


def test_run_onsets_bar_counts():
    counts = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 1), (2, 1)]
    cps = [
        {
            "step": s,
            "std": 1.0,
            "rankme": 10.0,
            "probe_r2": 1.0,
            "probe_r2_state": 0.1 * s,
            "by_k": {
                "5": {
                    "spearman_global": 1.0,
                    "spearman_local": 1.0,
                    "h1_ratio": 1.0,
                    "h1_count": c1,
                    "h2_count": c2,
                }
            },
        }
        for s, (c1, c2) in enumerate(counts)
    ]
    out = run_onsets({"params": {"ks": [5], "maxdim": 2}, "checkpoints": cps})
    assert out["h1_count>=1@k5"] == {"first": 1, "sustained": 1}
    assert out["h1_count>=2@k5"] == {"first": 2, "sustained": 2}
    assert out["h2_count>=1@k5"] == {"first": 3, "sustained": 3}
    assert out["probe_r2_state"] == {"first": 5, "sustained": 5}
    no_h2 = run_onsets({"params": {"ks": [5]}, "checkpoints": cps})
    assert "h2_count>=1@k5" not in no_h2 and "h1_count>=2@k5" in no_h2
