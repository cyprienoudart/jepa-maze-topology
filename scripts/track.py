"""Track scale, rank, linear position, geometry and topology over every checkpoint of runs.

    uv run python scripts/track.py [--runs pillar-vicreg-s0 ...] [--ks 5 10 20]
        [--n-landmarks 400] [--maxdim 1] [--n-landmarks-h2 200] [--workers 4]
        [--figures DIR]

For each run directory of ``$JEPA_MAZE_TOPOLOGY_DATA/runs/`` (all of them by default), every
checkpoint is measured with :func:`jepa_maze_topology.analysis.checkpoint_measures` against
the walking distances of the fixed set, and the result goes to
``$JEPA_MAZE_TOPOLOGY_DATA/tracking/<run>.json`` (format in ``jepa_maze_topology.analysis``).
``--maxdim 2`` adds H2 (on ``--n-landmarks-h2`` landmarks), for the torus. The reference
("truth") is the same pipeline on the true state coordinates of the fixed set
(:meth:`~jepa_maze_topology.env.Maze.state_coordinates`: the position, or the flat torus on a
periodic map), and ``probe_r2_state`` is the linear probe of those coordinates (equal to the
training-time ``probe_r2`` on maps with walls; on the torus, where (x, y) wraps and no linear
map can read it, the probe that can).
Then, in ``--figures`` (default ``$JEPA_MAZE_TOPOLOGY_DATA/figures/4.4/``):

- ``curves_k<k>.png``  every measure against the step, one column per map, k = the middle k
- ``k_sweep.png``      the k-dependent measures (Spearman, H1 ratio) for every k
- ``bars_k<k>.png``    the longest bar lifetimes (H1, and H2 with ``--maxdim 2``) against
  the step, k = the middle k, with those of the true positions: how many bars stand out
- ``onsets.json``      the onset step of every measure, per run, and the reference truth
- the onset table is also printed.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from jepa_maze_topology import data_dir  # noqa: E402
from jepa_maze_topology.analysis import (  # noqa: E402
    K_MEASURES,
    KS,
    LOCAL_RADIUS,
    N_LANDMARKS,
    N_LANDMARKS_H2,
    RANKME_EPS,
    THRESHOLDS,
    TRACKING_FORMAT_VERSION,
    checkpoint_measures,
    cloud_measures,
    run_onsets,
)
from jepa_maze_topology.data import load_dataset  # noqa: E402
from jepa_maze_topology.train import load_run, probe_r2  # noqa: E402

# Short names of the variants in the figures: what each one does to the latent.
VARIANT_LABEL = {
    "vicreg": "vicreg",
    "none": "sg",
    "none-nosg": "collapsed",
    "svreg-nosg": "svreg",
    "svreg_axis-nosg": "svreg-axis",
}
_REFERENCE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def reference(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Walking distances (cells) and true state coordinates of a run's fixed set."""
    run = load_run(run_dir)
    ds = load_dataset(Path(run.meta["dataset_path"]))
    pos = run.fixed["positions"]
    walk = np.asarray(ds.walk_graph().distances(pos), dtype=np.float64)
    return walk, ds.maze.state_coordinates(pos)


def _measure(job: tuple[str, int, tuple[int, ...], int | None, int, int | None]) -> dict:
    run_dir, step, ks, n_landmarks, maxdim, n_landmarks_h2 = job
    if run_dir not in _REFERENCE:  # once per worker and run
        _REFERENCE[run_dir] = reference(Path(run_dir))
    walk, state = _REFERENCE[run_dir]
    run = load_run(Path(run_dir))
    c = run.checkpoint(step)
    rec = checkpoint_measures(
        c["embeddings"],
        c["singular_values"],
        c["singular_values_raw"],
        float(c["probe_r2"]),
        float(c["eff_rank"]),
        walk,
        ks,
        n_landmarks,
        maxdim,
        n_landmarks_h2,
    )
    state_r2 = probe_r2(c["embeddings"], state, run.fixed["probe_fit"])
    return {"step": step, "probe_r2_state": state_r2, **rec}


def track_runs(
    run_dirs: list[Path],
    ks: tuple[int, ...],
    n_landmarks: int,
    workers: int,
    maxdim: int = 1,
    n_landmarks_h2: int = N_LANDMARKS_H2,
):
    jobs = [
        (str(d), s, ks, n_landmarks, maxdim, n_landmarks_h2)
        for d in run_dirs
        for s in load_run(d).steps
    ]
    with ProcessPoolExecutor(workers) as pool:
        done = list(pool.map(_measure, jobs, chunksize=4))
    records = []
    for d in run_dirs:
        run = load_run(d)
        cfg = run.meta["config"]
        walk, state = reference(d)
        truth = {
            str(k): cloud_measures(
                state, walk, k, n_landmarks, maxdim=maxdim, n_landmarks_h2=n_landmarks_h2
            )
            for k in ks
        }
        cps = sorted(
            (r for j, r in zip(jobs, done, strict=True) if j[0] == str(d)),
            key=lambda r: r["step"],
        )
        rec = {
            "format_version": TRACKING_FORMAT_VERSION,
            "run": d.name,
            "map": cfg["map"],
            "variant": cfg["regularizer"] + ("" if cfg["stop_grad"] else "-nosg"),
            "seed": cfg["seed"],
            "params": {
                "ks": list(ks),
                "n_landmarks": n_landmarks,
                "local_radius": LOCAL_RADIUS,
                "eps": RANKME_EPS,
                "maxdim": maxdim,
                "n_landmarks_h2": n_landmarks_h2,
            },
            "thresholds": THRESHOLDS,
            "truth": truth,
            "checkpoints": cps,
        }
        rec["onsets"] = run_onsets(rec)
        records.append(rec)
    return records


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    # allow_nan: a single H1 bar has an infinite ratio, written as Infinity (see analysis).
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.rename(path)


def _series(rec: dict, key: str, k: int | None):
    xs = [max(c["step"], 0.5) for c in rec["checkpoints"]]  # step 0 drawn at 0.5
    ys = [(c["by_k"][str(k)] if k is not None else c)[key] for c in rec["checkpoints"]]
    return xs, [np.nan if y is None else y for y in ys]


def variant_colors(records: list[dict]) -> dict[str, str]:
    """One color per variant: the known ones in :data:`VARIANT_LABEL` order, then the others
    (any registered regularizer can be tracked) sorted, on the following colors."""
    known = list(VARIANT_LABEL)
    other = sorted({r["variant"] for r in records} - set(known))
    return {v: f"C{i}" for i, v in enumerate(known + other)}


def _style(rec: dict, colors: dict[str, str]) -> dict:
    return {
        "color": colors[rec["variant"]],
        "ls": "-" if rec["seed"] == 0 else "--",
        "lw": 1.2,
        "label": f"{VARIANT_LABEL.get(rec['variant'], rec['variant'])} s{rec['seed']}",
    }


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    tmp = path.with_name(f".{path.name}.tmp.png")
    fig.savefig(tmp, dpi=100)
    plt.close(fig)
    tmp.rename(path)


def plot_curves(records: list[dict], k: int, path: Path) -> None:
    maps = sorted({r["map"] for r in records})
    rows = [
        ("std", None, "mean std per dim", "log"),
        ("rankme", None, "RankMe (Eq. 1)", "linear"),
        ("probe_r2", None, "position probe R^2 (held out)", "linear"),
        ("spearman_global", k, f"Spearman global, k={k}", "linear"),
        ("spearman_local", k, f"Spearman local (<=1 cell), k={k}", "linear"),
        ("h1_ratio", k, f"H1 longest / second, k={k}", "log"),
    ]
    colors = variant_colors(records)
    fig, axes = plt.subplots(len(rows), len(maps), figsize=(6 * len(maps), 2.6 * len(rows)))
    axes = np.atleast_2d(axes).reshape(len(rows), len(maps))
    for col, m in enumerate(maps):
        for row, (key, kk, label, yscale) in enumerate(rows):
            ax = axes[row, col]
            for r in (r for r in records if r["map"] == m):
                ax.plot(*_series(r, key, kk), **_style(r, colors))
            ax.axhline(THRESHOLDS[key], color="k", lw=0.6, ls=":")
            if kk is not None:
                truth = records[[r["map"] for r in records].index(m)]["truth"][str(kk)][key]
                if truth is not None:
                    ax.axhline(truth, color="0.5", lw=0.8, ls="-.", label="true positions")
            ax.set(xscale="log", yscale=yscale, title=f"{m}: {label}")
            if row == len(rows) - 1:
                ax.set_xlabel("optimizer step (0 at 0.5)")
        axes[0, col].legend(fontsize=7)
    _save(fig, path)


def plot_k_sweep(records: list[dict], ks: tuple[int, ...], path: Path) -> None:
    maps = sorted({r["map"] for r in records})
    colors = variant_colors(records)
    fig, axes = plt.subplots(
        len(maps) * len(K_MEASURES),
        len(ks),
        figsize=(5 * len(ks), 2.5 * 3 * len(maps)),
        squeeze=False,  # always 2-D, even with a single k
    )
    for i, (m, key) in enumerate((m, key) for m in maps for key in K_MEASURES):
        for j, k in enumerate(ks):
            ax = axes[i, j]
            for r in (r for r in records if r["map"] == m):
                ax.plot(*_series(r, key, k), **_style(r, colors))
            ax.axhline(THRESHOLDS[key], color="k", lw=0.6, ls=":")
            ax.set(xscale="log", yscale="log" if key == "h1_ratio" else "linear")
            ax.set_title(f"{m}: {key}, k={k}", fontsize=9)
        axes[i, 0].legend(fontsize=6)
    _save(fig, path)


def plot_bars(records: list[dict], k: int, path: Path) -> None:
    """Longest lifetimes against the step, one row per run and dimension, truth dashed."""
    rows = [(r, d) for r in records for d in (1, 2) if f"h{d}_top" in r["truth"][str(k)]]
    fig, axes = plt.subplots(len(rows), 1, figsize=(8, 2.4 * len(rows)), squeeze=False)
    for ax, (r, dim) in zip(axes[:, 0], rows, strict=True):
        steps = [max(c["step"], 0.5) for c in r["checkpoints"]]
        tops = [c["by_k"][str(k)][f"h{dim}_top"] for c in r["checkpoints"]]
        truth = r["truth"][str(k)][f"h{dim}_top"]
        for i in range(len(truth)):
            color = f"C{i}"
            ax.plot(
                steps,
                [t[i] if i < len(t) else 0.0 for t in tops],
                color=color,
                lw=1.2,
                label=f"bar {i + 1}",
            )
            ax.axhline(truth[i], color=color, lw=0.8, ls="--")
        counts = [c["by_k"][str(k)][f"h{dim}_count"] for c in r["checkpoints"]]
        tc = r["truth"][str(k)][f"h{dim}_count"]
        ax.set(
            xscale="log",
            ylabel="lifetime",
            title=f"{r['run']}: H{dim}, k={k}; count at the end {counts[-1]}, truth {tc} (dashed)",
        )
        ax.legend(fontsize=6, ncol=5)
    axes[-1, 0].set_xlabel("optimizer step (0 at 0.5)")
    _save(fig, path)


def onset_table(records: list[dict], ks: tuple[int, ...]) -> list[str]:
    cols = ["std", "rankme", "probe_r2", "probe_r2_state"]
    cols += [f"{m}@k{k}" for m in K_MEASURES for k in ks]
    cols += [c for c in records[0]["onsets"] if "_count>=" in c]
    lines = ["run\t" + "\t".join(cols) + "\t(first / sustained)"]
    for r in records:
        cells = [f"{r['onsets'][c]['first']}/{r['onsets'][c]['sustained']}" for c in cols]
        lines.append(r["run"] + "\t" + "\t".join(cells))
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", default=None, help="run names (default: all)")
    parser.add_argument("--ks", nargs="+", type=int, default=list(KS))
    parser.add_argument("--n-landmarks", type=int, default=N_LANDMARKS)
    parser.add_argument("--maxdim", type=int, default=1, choices=(1, 2), help="2 adds H2")
    parser.add_argument("--n-landmarks-h2", type=int, default=N_LANDMARKS_H2)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--figures", type=Path, default=None, help="default: $DATA/figures/4.4")
    args = parser.parse_args()
    runs_root = data_dir() / "runs"
    names = args.runs or sorted(
        p.name for p in runs_root.iterdir() if (p / "metrics.json").exists()
    )
    ks = tuple(args.ks)
    out = data_dir() / "tracking"
    figures = args.figures or data_dir() / "figures" / "4.4"
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    records = track_runs(
        [runs_root / n for n in names],
        ks,
        args.n_landmarks,
        args.workers,
        args.maxdim,
        args.n_landmarks_h2,
    )
    for r in records:
        write_json(out / f"{r['run']}.json", r)
    k_mid = ks[len(ks) // 2]
    plot_curves(records, k_mid, figures / f"curves_k{k_mid}.png")
    plot_k_sweep(records, ks, figures / "k_sweep.png")
    plot_bars(records, k_mid, figures / f"bars_k{k_mid}.png")
    write_json(
        figures / "onsets.json",
        {
            r["run"]: {"onsets": r["onsets"], "truth": r["truth"], "thresholds": THRESHOLDS}
            for r in records
        },
    )
    print("\n".join(onset_table(records, ks)))
    print(f"tracking in {out}; figures in {figures}")


if __name__ == "__main__":
    main()
