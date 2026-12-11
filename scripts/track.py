"""Track scale, rank, linear position, geometry and topology over every checkpoint of runs.

    uv run python scripts/track.py [--runs pillar-vicreg-s0 ...] [--ks 5 10 20]
        [--n-landmarks 400] [--workers 4]

For each run directory of ``$JEPA_MAZE_TOPOLOGY_DATA/runs/`` (all of them by default), every
checkpoint is measured with :func:`jepa_maze_topology.analysis.checkpoint_measures` against
the walking distances of the fixed set, and the result goes to
``$JEPA_MAZE_TOPOLOGY_DATA/tracking/<run>.json`` (format in ``jepa_maze_topology.analysis``).
Then, in ``$JEPA_MAZE_TOPOLOGY_DATA/figures/4.4/``:

- ``curves_k<k>.png``  every measure against the step, one column per map, k = the middle k
- ``k_sweep.png``      the k-dependent measures (Spearman, H1 ratio) for every k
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
    RANKME_EPS,
    THRESHOLDS,
    TRACKING_FORMAT_VERSION,
    checkpoint_measures,
    cloud_measures,
    run_onsets,
)
from jepa_maze_topology.data import load_dataset  # noqa: E402
from jepa_maze_topology.train import load_run  # noqa: E402

# Short names of the variants in the figures: what each one does to the latent.
VARIANT_LABEL = {
    "vicreg": "vicreg",
    "none": "sg",
    "none-nosg": "collapsed",
    "svreg-nosg": "svreg",
    "svreg_axis-nosg": "svreg-axis",
}
_WALK: dict[str, np.ndarray] = {}


def walk_distances(run_dir: Path) -> np.ndarray:
    """Walking distances (cells) between the points of a run's fixed set."""
    run = load_run(run_dir)
    ds = load_dataset(Path(run.meta["dataset_path"]))
    return np.asarray(ds.walk_graph().distances(run.fixed["positions"]), dtype=np.float64)


def _measure(job: tuple[str, int, tuple[int, ...], int | None]) -> dict:
    run_dir, step, ks, n_landmarks = job
    if run_dir not in _WALK:  # once per worker and run
        _WALK[run_dir] = walk_distances(Path(run_dir))
    c = load_run(Path(run_dir)).checkpoint(step)
    rec = checkpoint_measures(
        c["embeddings"],
        c["singular_values"],
        c["singular_values_raw"],
        float(c["probe_r2"]),
        float(c["eff_rank"]),
        _WALK[run_dir],
        ks,
        n_landmarks,
    )
    return {"step": step, **rec}


def track_runs(run_dirs: list[Path], ks: tuple[int, ...], n_landmarks: int, workers: int):
    jobs = [(str(d), s, ks, n_landmarks) for d in run_dirs for s in load_run(d).steps]
    with ProcessPoolExecutor(workers) as pool:
        done = list(pool.map(_measure, jobs, chunksize=4))
    records = []
    for d in run_dirs:
        run = load_run(d)
        cfg = run.meta["config"]
        walk = walk_distances(d)
        truth = {str(k): cloud_measures(run.fixed["positions"], walk, k, n_landmarks) for k in ks}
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
        len(maps) * len(K_MEASURES), len(ks), figsize=(5 * len(ks), 2.5 * 3 * len(maps))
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


def onset_table(records: list[dict], ks: tuple[int, ...]) -> list[str]:
    cols = ["std", "rankme", "probe_r2"] + [f"{m}@k{k}" for m in K_MEASURES for k in ks]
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

    records = track_runs([runs_root / n for n in names], ks, args.n_landmarks, args.workers)
    for r in records:
        write_json(out / f"{r['run']}.json", r)
    k_mid = ks[len(ks) // 2]
    plot_curves(records, k_mid, figures / f"curves_k{k_mid}.png")
    plot_k_sweep(records, ks, figures / "k_sweep.png")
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
