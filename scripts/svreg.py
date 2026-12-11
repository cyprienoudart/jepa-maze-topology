"""Compare the regularizers of Ren et al. on the mazes: content, geometry and topology.

    uv run python scripts/svreg.py [--methods none vicreg svreg-nosg svreg_axis-nosg]
        [--maps pillar u] [--seeds 0 1] [--k 10] [--suffix=-w100] [--workers 4] [--reuse]

Reads the runs ``$JEPA_MAZE_TOPOLOGY_DATA/runs/<map>-<method><suffix>-s<seed>/`` (written by
``scripts/train.py``) and their tracking files ``$JEPA_MAZE_TOPOLOGY_DATA/tracking/<run>.json``
(written by ``scripts/track.py``). At every checkpoint it adds the measures of Ren et al.
(arXiv 2611.35007) that the tracking does not have:

- ``jaggedness``   J (Eq. 4) of the held-out trajectories, re-embedded from the saved weights
- ``pr``           participation ratio (Eq. 5) of the fixed-set embeddings
- ``l2_global``, ``l2_local``  Spearman between the straight-line (L2) latent distance, the
  one of the paper, and the walking distance (the tracking uses the kNN-graph distance)

Then writes, in ``$JEPA_MAZE_TOPOLOGY_DATA/figures/4.8/``:

- ``compare.json``  every run: the per-checkpoint measures, the final ones, the onsets
- ``table.txt``     the final table per method (mean and std over maps and seeds, and per
  map) and the median onset step of position, geometry and loop per method and map (the
  U map has no hole: no loop is expected there); also printed
- ``curves.png``    J, PR, L2 Spearman, probe R^2, kNN Spearman and H1 ratio against the step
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
import torch  # noqa: E402
from scipy.spatial.distance import pdist, squareform  # noqa: E402

from jepa_maze_topology import data_dir  # noqa: E402
from jepa_maze_topology.analysis import distance_spearman  # noqa: E402
from jepa_maze_topology.data import load_dataset  # noqa: E402
from jepa_maze_topology.geometry import jaggedness, participation_ratio  # noqa: E402
from jepa_maze_topology.train import (  # noqa: E402
    TrainConfig,
    build_model,
    embed,
    load_run,
    split_trajectories,
)

METHOD_LABEL = {
    "none": "SG",
    "vicreg": "VICReg",
    "svreg-nosg": "SVReg",
    "svreg_axis-nosg": "SVReg axis",
}
# Final-table columns: (key, header); keys with @ come from the tracking at the chosen k.
COLUMNS = [
    ("probe_r2", "R2 probe"),
    ("l2_global", "rho L2 glob"),
    ("l2_local", "rho L2 loc"),
    ("spearman_global@", "rho kNN glob"),
    ("spearman_local@", "rho kNN loc"),
    ("jaggedness", "J"),
    ("pr", "PR"),
    ("h1_longest@", "H1 longest"),
    ("h1_ratio@", "H1 ratio"),
]
ONSETS = [("probe_r2", "position"), ("spearman_global@", "geometry"), ("h1_ratio@", "loop")]


def run_name(map_name: str, method: str, suffix: str, seed: int) -> str:
    return f"{map_name}-{method}{suffix}-s{seed}"


def _measure_run(job: tuple[str, int]) -> dict:
    """Ren et al.'s extra measures at every checkpoint of one run (CPU)."""
    run_dir, n_traj = job
    torch.set_num_threads(1)
    run = load_run(Path(run_dir))
    cfg = TrainConfig(**run.meta["config"])
    ds = load_dataset(Path(run.meta["dataset_path"]))
    _, val = split_trajectories(ds.frames.shape[0], cfg.val_fraction)
    val = val[:n_traj]
    frames = torch.from_numpy(np.asarray(ds.frames[val]))  # (N, T+1, S, S)
    walk = np.asarray(ds.walk_graph().distances(run.fixed["positions"]), dtype=np.float64)
    model = build_model(cfg, action_dim=ds.actions.shape[-1], image_size=ds.frames.shape[-1])
    out = []
    for step in run.steps:
        model.load_state_dict(torch.load(run.path / f"step_{step:06d}.pt", map_location="cpu"))
        model.eval()
        z = embed(model, frames.reshape(-1, *frames.shape[2:])).reshape(
            len(val), -1, cfg.latent_dim
        )
        emb = run.checkpoint(step)["embeddings"]
        l2 = distance_spearman(squareform(pdist(emb.astype(np.float64))), walk)
        out.append(
            {
                "step": step,
                "jaggedness": jaggedness(z),
                "pr": participation_ratio(emb),
                "l2_global": l2["spearman_global"],
                "l2_local": l2["spearman_local"],
            }
        )
    return {"run": Path(run_dir).name, "checkpoints": out}


def merge(extra: dict, tracking: dict, k: int) -> dict:
    """Per-checkpoint records with the tracking measures at ``k`` keyed ``<measure>@``."""
    by_step = {c["step"]: c for c in tracking["checkpoints"]}
    cps = []
    for c in extra["checkpoints"]:
        t = by_step[c["step"]]
        cps.append(
            {
                **c,
                "probe_r2": t["probe_r2"],
                "std": t["std"],
                **{f"{m}@": v for m, v in t["by_k"][str(k)].items()},
            }
        )
    onsets = {
        key: tracking["onsets"][key.replace("@", f"@k{k}") if "@" in key else key]["sustained"]
        for key, _ in ONSETS
    }
    return {
        "run": extra["run"],
        "map": tracking["map"],
        "method": tracking["variant"],
        "seed": tracking["seed"],
        "checkpoints": cps,
        "final": cps[-1],
        "onsets": onsets,
    }


def _mean_std(values: list) -> str:
    v = np.array([np.nan if x is None else float(x) for x in values], dtype=np.float64)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return "-"
    if np.isinf(v).any():
        return f"inf ({np.isinf(v).sum()}/{len(v)})"
    return f"{v.mean():.2f}+-{v.std():.2f}" if len(v) > 1 else f"{v[0]:.2f}"


def _median_step(values: list) -> str:
    v = [x for x in values if x is not None]
    never = len(values) - len(v)
    med = f"{int(np.median(v))}" if v else "never"
    return med + (f" ({never}/{len(values)} never)" if never and v else "")


def table(records: list[dict], methods: list[str]) -> list[str]:
    head = ["method", "scope"] + [h for _, h in COLUMNS]
    lines = ["\t".join(head)]
    maps = sorted({r["map"] for r in records})
    for m in methods:
        rs = [r for r in records if r["method"] == m]
        for scope in ["all", *maps]:
            sel = rs if scope == "all" else [r for r in rs if r["map"] == scope]
            cells = [_mean_std([r["final"][key] for r in sel]) for key, _ in COLUMNS]
            lines.append("\t".join([METHOD_LABEL.get(m, m), scope, *cells]))
    lines.append("")
    lines.append("median sustained onset step per map (" + ", ".join(n for _, n in ONSETS) + ")")
    for m in methods:
        for mp in maps:
            rs = [r for r in records if r["method"] == m and r["map"] == mp]
            cells = [f"{n} {_median_step([r['onsets'][key] for r in rs])}" for key, n in ONSETS]
            lines.append(f"{METHOD_LABEL.get(m, m)}\t{mp}\t" + "\t".join(cells))
    return lines


def plot(records: list[dict], methods: list[str], k: int, path: Path) -> None:
    rows = [
        ("probe_r2", "position probe R^2", "linear"),
        ("l2_global", "Spearman L2 global", "linear"),
        ("l2_local", "Spearman L2 local (<=1 cell)", "linear"),
        ("spearman_global@", f"Spearman kNN global, k={k}", "linear"),
        ("jaggedness", "jaggedness J (Eq. 4)", "log"),
        ("pr", "participation ratio (Eq. 5)", "linear"),
        ("h1_ratio@", f"H1 longest / second, k={k}", "log"),
    ]
    maps = sorted({r["map"] for r in records})
    colors = {m: f"C{i}" for i, m in enumerate(methods)}
    fig, axes = plt.subplots(len(rows), len(maps), figsize=(6 * len(maps), 2.5 * len(rows)))
    axes = np.atleast_2d(axes).reshape(len(rows), len(maps))
    for col, mp in enumerate(maps):
        for row, (key, label, yscale) in enumerate(rows):
            ax = axes[row, col]
            for r in (r for r in records if r["map"] == mp):
                xs = [max(c["step"], 0.5) for c in r["checkpoints"]]
                ys = [np.nan if c[key] is None else c[key] for c in r["checkpoints"]]
                ax.plot(
                    xs,
                    ys,
                    color=colors[r["method"]],
                    ls="-" if r["seed"] == 0 else "--",
                    lw=1.2,
                    label=f"{METHOD_LABEL.get(r['method'], r['method'])} s{r['seed']}",
                )
            ax.set(xscale="log", yscale=yscale, title=f"{mp}: {label}")
            if row == len(rows) - 1:
                ax.set_xlabel("optimizer step (0 at 0.5)")
        axes[0, col].legend(fontsize=7)
    fig.tight_layout()
    tmp = path.with_name(f".{path.name}.tmp.png")
    fig.savefig(tmp, dpi=100)
    plt.close(fig)
    tmp.rename(path)


def write(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text)
    tmp.rename(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--methods", nargs="+", default=list(METHOD_LABEL))
    parser.add_argument("--maps", nargs="+", default=["pillar", "u"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--suffix", default="", help="name suffix of the SVReg runs, e.g. -w10")
    parser.add_argument("--k", type=int, default=10, help="k of the tracking measures")
    parser.add_argument("--n-traj", type=int, default=40, help="held-out trajectories for J")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--figures", type=Path, default=None, help="default: $DATA/figures/4.8")
    parser.add_argument(
        "--reuse", action="store_true", help="redraw from compare.json, measure nothing"
    )
    args = parser.parse_args()
    figures = args.figures or data_dir() / "figures" / "4.8"
    figures.mkdir(parents=True, exist_ok=True)

    names = []
    for mp in args.maps:
        for m in args.methods:
            suffix = args.suffix if m.startswith("svreg") else ""
            names.extend(run_name(mp, m, suffix, s) for s in args.seeds)
    if args.reuse:
        saved = json.loads((figures / "compare.json").read_text())
        by_run = {r["run"]: r for r in saved["runs"]}
        if saved["k"] != args.k or not set(names) <= set(by_run):
            raise SystemExit(f"{figures / 'compare.json'} lacks k={args.k} or some of {names}")
        records = [by_run[n] for n in names]
    else:
        runs = data_dir() / "runs"
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [(str(runs / n), args.n_traj) for n in names]
            extras = list(pool.map(_measure_run, jobs))
        records = []
        for name, extra in zip(names, extras, strict=True):
            tracking = json.loads((data_dir() / "tracking" / f"{name}.json").read_text())
            records.append(merge(extra, tracking, args.k))

    lines = table(records, args.methods)
    write(figures / "compare.json", json.dumps({"k": args.k, "runs": records}, indent=1) + "\n")
    write(figures / "table.txt", "\n".join(lines) + "\n")
    plot(records, args.methods, args.k, figures / "curves.png")
    print("\n".join(lines))
    print(f"figures in {figures}")


if __name__ == "__main__":
    main()
