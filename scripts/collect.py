"""Collect the pillar and U datasets, then check the ground-truth topology of true positions.

    uv run python scripts/collect.py [--maps pillar u] [--n-traj 200] [--steps 100] [--seed 0]

Writes ``$JEPA_MAZE_TOPOLOGY_DATA/mazes/<map>/`` (format in ``jepa_maze_topology.data``),
plus ``coverage.png`` and ``topology.json`` in ``$JEPA_MAZE_TOPOLOGY_DATA/mazes/``.

Topology check: persistent homology (ripser, H0 and H1) of a random subsample of true
positions, with Euclidean distances and with walking distances. A clear H1 bar is expected
for the pillar map and none for the U map, at least with walking distances (Euclidean
distances can bridge the two arms of the U across its inner wall).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from ripser import ripser  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402

from jepa_maze_topology import data_dir  # noqa: E402
from jepa_maze_topology.data import Dataset, generate, save_dataset  # noqa: E402
from jepa_maze_topology.env import MAPS  # noqa: E402

# A loop is "clear" when its H1 bar lives at least CLEAR_MIN (in cells) and CLEAR_RATIO times
# longer than the next bar; "no loop" when no H1 bar lives CLEAR_MIN or longer. Sampling noise
# (500 points, about 0.25 cell apart) gives bars of about 0.5 cell.
CLEAR_MIN = 1.0
CLEAR_RATIO = 3.0


def topology_check(ds: Dataset, n_points: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    flat = np.asarray(ds.positions).reshape(-1, 2)
    pts = flat[rng.choice(len(flat), size=n_points, replace=False)]
    out: dict = {"n_points": n_points}
    for metric, dist in [
        ("euclidean", cdist(pts, pts)),
        ("walking", ds.walk_graph().distances(pts)),
    ]:
        h1 = ripser(dist, maxdim=1, distance_matrix=True)["dgms"][1]
        life = np.sort(h1[:, 1] - h1[:, 0])[::-1]
        top1 = life[0] if len(life) else 0.0
        top2 = life[1] if len(life) > 1 else 0.0
        out[metric] = {
            "h1_top_lifetimes": [round(float(v), 3) for v in life[:3]],
            "top1_over_top2": round(float(top1 / max(top2, 1e-9)), 2),
            "clear_loop": bool(top1 >= CLEAR_MIN and top1 >= CLEAR_RATIO * top2),
            "no_loop": bool(top1 < CLEAR_MIN),
            "diagram": h1.tolist(),
        }
    return out


def _without_diagram(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "diagram"}


def plot(datasets: dict[str, Dataset], topo: dict, path: Path) -> None:
    n = len(datasets)
    fig, axes = plt.subplots(n, 5, figsize=(17, 3.6 * n), squeeze=False)
    for row, (name, ds) in zip(axes, datasets.items(), strict=True):
        maze = ds.maze
        pos = np.asarray(ds.positions)
        ax = row[0]
        ax.imshow(maze.walls, cmap="Greys", extent=(0, maze.width, maze.height, 0), alpha=0.6)
        ax.hist2d(
            pos[..., 0].ravel(),
            pos[..., 1].ravel(),
            bins=4 * maze.width,
            range=[[0, maze.width], [0, maze.height]],
            cmap="viridis",
            norm=LogNorm(),
        )
        for k in range(3):
            ax.plot(pos[k, :, 0], pos[k, :, 1], lw=1, color="tab:red")
        ax.set(title=f"{name}: log coverage, {pos.shape[0]}x{pos.shape[1]}", aspect="equal")
        ax.set_xlim(0, maze.width)
        ax.set_ylim(maze.height, 0)
        for ax, t in zip(row[1:3], (0, pos.shape[1] - 1), strict=True):
            ax.imshow(ds.frames[0, t], cmap="gray", vmin=0, vmax=255)
            ax.set(title=f"frame t={t}", xticks=[], yticks=[])
        for ax, metric in zip(row[3:], ("euclidean", "walking"), strict=True):
            dgm = np.array(topo[name][metric]["diagram"]).reshape(-1, 2)
            hi = max(1.0, float(dgm.max()) if len(dgm) else 1.0) * 1.05
            ax.scatter(dgm[:, 0], dgm[:, 1], s=10)
            ax.plot([0, hi], [0, hi], color="grey", lw=0.8)
            ax.set(title=f"H1, {metric} distances", xlabel="birth", ylabel="death")
            ax.set_xlim(0, hi)
            ax.set_ylim(0, hi)
    fig.tight_layout()
    tmp = path.with_name(f".{path.name}.tmp.png")
    fig.savefig(tmp, dpi=110)
    plt.close(fig)
    tmp.rename(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--maps", nargs="+", default=list(MAPS), choices=list(MAPS))
    parser.add_argument("--n-traj", type=int, default=200)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ph-points", type=int, default=500)
    parser.add_argument("--out", type=Path, default=None, help="default: $DATA/mazes")
    args = parser.parse_args()
    out = args.out or data_dir() / "mazes"

    datasets, topo = {}, {}
    for offset, name in enumerate(args.maps):
        t0 = time.time()
        ds = generate(MAPS[name], seed=args.seed + offset, n_traj=args.n_traj, steps=args.steps)
        save_dataset(ds, out / name)
        topo[name] = topology_check(ds, args.ph_points, seed=args.seed)
        datasets[name] = ds
        summary = {m: _without_diagram(topo[name][m]) for m in ("euclidean", "walking")}
        print(f"{name}: {ds.frames.shape} frames in {time.time() - t0:.1f}s, {summary}")

    report = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "criteria": {"clear_min": CLEAR_MIN, "clear_ratio": CLEAR_RATIO},
        "maps": {
            n: {m: _without_diagram(t[m]) for m in ("euclidean", "walking")}
            for n, t in topo.items()
        },
    }
    tmp = out / ".topology.json.tmp"
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.rename(out / "topology.json")
    plot(datasets, topo, out / "coverage.png")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
