import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "track.py"


@pytest.fixture(scope="module")
def track():
    spec = importlib.util.spec_from_file_location("track_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(map_name, ks, seed=0):
    by_k = {
        str(k): {
            "spearman_global": 0.9,
            "spearman_local": 0.8,
            "h1_ratio": 3.0,
            "h1_top": [2.0, 1.9, 0.3, 0.2, 0.1],
            "h1_count": 2,
        }
        for k in ks
    }
    return {
        "run": f"{map_name}-vicreg-s{seed}",
        "map": map_name,
        "variant": "vicreg",
        "seed": seed,
        "truth": by_k,
        "checkpoints": [{"step": s, "by_k": by_k} for s in (0, 10, 100)],
    }


@pytest.mark.parametrize("ks", [(10,), (5, 10, 20)])
@pytest.mark.parametrize("maps", [("twopillar",), ("pillar", "u")])
def test_k_sweep_and_bars_plot_any_number_of_k_and_maps(track, tmp_path, ks, maps):
    records = [record(m, ks) for m in maps]
    track.plot_k_sweep(records, ks, tmp_path / "k_sweep.png")
    track.plot_bars(records, ks[0], tmp_path / "bars.png")
    assert (tmp_path / "k_sweep.png").stat().st_size > 0
    assert (tmp_path / "bars.png").stat().st_size > 0
