"""Datasets of random trajectories in the mazes of :mod:`jepa_maze_topology.env`.

Format (version 1), one directory per map, written by ``scripts/collect.py`` under
``$JEPA_MAZE_TOPOLOGY_DATA/mazes/<map>/`` (outside the repository). N trajectories of
T steps each, so T + 1 states per trajectory:

- ``frames.npy``     uint8   (N, T+1, S, S)  top-down grayscale image of each state
  (S = 64 by default; free 0, walls 100, agent 255)
- ``positions.npy``  float32 (N, T+1, 2)     true continuous position (x, y), in cells:
  x along columns, y along rows (down), as in the image; pixel = position * S / grid size
- ``velocities.npy`` float32 (N, T+1, 2)     velocity in cells per step
- ``actions.npy``    float32 (N, T, 2)       action in [-1, 1]^2; ``actions[:, t]`` takes
  state t to state t + 1 (for an action-conditioned JEPA: frame t, action t -> frame t + 1)
- ``angles.npy``     float32 (N, T+1)        angle of the position around the map center
  (the grid center ``meta["center"]``: the pillar's center on the pillar map, inside the
  inner wall on the U map), ``atan2(y - cy, x - cx)`` in (-pi, pi]
- ``walk_nodes.npy`` float32 (M, 2)          nodes of the fine grid of the free space
- ``walk_dist.npy``  float32 (M, M)          walking (geodesic) distances between nodes;
  the walking distance between two positions is that of their nearest nodes
  (:meth:`Dataset.walk_graph` then :meth:`~jepa_maze_topology.env.WalkGraph.distances`)
- ``meta.json``      map name, ASCII grid and ``periodic`` (True for a torus map; absent in
  datasets written before periodic maps existed, which all have walls: read as False),
  seed, dynamics, sizes, format version

Trajectories are independent (uniform free start, at rest, own random actions), so any
split by trajectory index is a fair train / validation split. Load with
:func:`load_dataset`, which memory-maps the arrays.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from jepa_maze_topology.env import (
    Dynamics,
    Maze,
    WalkGraph,
    angle_around,
    build_walk_graph,
    maze_from_ascii,
    render,
    simulate,
)

FORMAT_VERSION = 1
ARRAYS = ("frames", "positions", "velocities", "actions", "angles", "walk_nodes", "walk_dist")


@dataclass
class Dataset:
    """One map's trajectories; arrays as described in the module docstring."""

    maze: Maze
    meta: dict
    frames: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    actions: np.ndarray
    angles: np.ndarray
    walk_nodes: np.ndarray
    walk_dist: np.ndarray

    def walk_graph(self) -> WalkGraph:
        return WalkGraph(
            nodes=self.walk_nodes, dist=self.walk_dist, resolution=self.meta["walk_resolution"]
        )


def generate(
    maze: Maze,
    seed: int,
    n_traj: int = 200,
    steps: int = 100,
    dynamics: Dynamics | None = None,
    image_size: int = 64,
    persistence: float = 0.9,
    walk_resolution: int = 4,
) -> Dataset:
    """Simulate, render and measure one map; deterministic for a given ``seed``."""
    dynamics = dynamics or Dynamics()
    rng = np.random.default_rng(seed)
    traj = simulate(maze, dynamics, n_traj, steps, rng, persistence)
    graph = build_walk_graph(maze, dynamics.radius, walk_resolution)
    meta = {
        "format_version": FORMAT_VERSION,
        "map": maze.name,
        "ascii": maze.to_ascii(),
        "periodic": maze.periodic,
        "center": maze.center.tolist(),
        "seed": seed,
        "n_traj": n_traj,
        "steps": steps,
        "image_size": image_size,
        "persistence": persistence,
        "walk_resolution": walk_resolution,
        "dynamics": asdict(dynamics),
    }
    return Dataset(
        maze=maze,
        meta=meta,
        frames=render(maze, traj["positions"], dynamics.radius, image_size),
        positions=traj["positions"].astype(np.float32),
        velocities=traj["velocities"].astype(np.float32),
        actions=traj["actions"].astype(np.float32),
        angles=angle_around(traj["positions"], maze.center).astype(np.float32),
        walk_nodes=graph.nodes.astype(np.float32),
        walk_dist=graph.dist,
    )


def save_dataset(dataset: Dataset, path: Path) -> None:
    """Write to ``path`` through a temporary directory renamed at the end (no half dataset)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    old = path.with_name(f".{path.name}.old-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    for name in ARRAYS:
        np.save(tmp / f"{name}.npy", getattr(dataset, name))
    (tmp / "meta.json").write_text(json.dumps(dataset.meta, indent=2) + "\n")
    if path.exists():
        path.rename(old)
    tmp.rename(path)
    shutil.rmtree(old, ignore_errors=True)


def load_dataset(path: Path, mmap: bool = True) -> Dataset:
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    if meta["format_version"] != FORMAT_VERSION:
        raise ValueError(f"dataset format {meta['format_version']}, expected {FORMAT_VERSION}")
    arrays = {
        name: np.load(path / f"{name}.npy", mmap_mode="r" if mmap else None) for name in ARRAYS
    }
    maze = maze_from_ascii(meta["ascii"], meta["map"], periodic=meta.get("periodic", False))
    return Dataset(maze=maze, meta=meta, **arrays)
