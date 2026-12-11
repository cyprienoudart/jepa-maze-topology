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


def test_style_accepts_every_variant(track):
    records = [
        {"variant": v, "seed": 0}
        for v in ("vicreg", "svreg-nosg", "svreg_axis-nosg", "some_new-nosg", "other")
    ]
    colors = track.variant_colors(records)
    styles = [track._style(r, colors) for r in records]
    assert len({s["color"] for s in styles}) == len(records)
    assert styles[1]["label"] == "svreg s0"
    assert styles[3]["label"] == "some_new-nosg s0"
    # the known variants keep their colors whatever else is tracked
    assert colors["vicreg"] == track.variant_colors(records[:1])["vicreg"] == "C0"
