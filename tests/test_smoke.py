import numpy as np
import pytest
from ripser import ripser

import jepa_maze_topology


def test_package_imports():
    assert jepa_maze_topology.__version__


def test_data_dir_requires_env(monkeypatch, tmp_path):
    monkeypatch.delenv("JEPA_MAZE_TOPOLOGY_DATA", raising=False)
    with pytest.raises(RuntimeError):
        jepa_maze_topology.data_dir()
    monkeypatch.setenv("JEPA_MAZE_TOPOLOGY_DATA", str(tmp_path))
    assert jepa_maze_topology.data_dir() == tmp_path


def test_ripser_sees_one_loop_in_a_circle():
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    circle = np.stack([np.cos(t), np.sin(t)], axis=1)
    h1 = ripser(circle, maxdim=1)["dgms"][1]
    long_bars = h1[(h1[:, 1] - h1[:, 0]) > 0.5]
    assert len(long_bars) == 1
