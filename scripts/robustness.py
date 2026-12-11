"""Robustness of the onsets of 4.4: sampling of the cloud, k, number of points, PCA, seeds.

    uv run python scripts/robustness.py [--runs pillar-none-s0 ...] [--workers 2]
        [--ks 5 10 20 40] [--ns 250 500 1000 2000] [--pcas 0 6 16] [--replot]
        [--figures DIR]

Two nested image sets per map, the same for every run and every choice
(:mod:`jepa_maze_topology.robustness`):

- ``traj``     held-out trajectory states, starting with the fixed set of 4.4 (so n = 1000 is
  the 4.4 cloud), then the other held-out states in a random order;
- ``uniform``  positions spread evenly over the free space (maxmin of a dense uniform pool),
  rendered with :func:`jepa_maze_topology.env.render`.

Every checkpoint of every run is re-encoded on the CPU from its weights (``step_<s>.pt``), and
each cloud is measured with the 4.4 pipeline (:func:`~jepa_maze_topology.robustness
.cell_measures`). At every checkpoint: the ``BASE`` cells (uniform, n = 1000, k = 10 and 20,
no PCA). At the ``GRID_STEPS`` (step 0 and the checkpoints of 4.7): the whole grid, the
``uniform`` set on k x n x PCA and the ``traj`` set on k x n without PCA. On the pillar and U
maps, the sector test (a ring of 30 degree sectors cut out around the center) runs on
n = 1000 without PCA, for ``SECTOR_KS`` at the grid steps and ``SECTOR_KS_BASE`` elsewhere.
The truth (the true state coordinates of the same sets) is measured on the k x n grid.
One thread per worker process.

Output under ``$JEPA_MAZE_TOPOLOGY_DATA``:

- ``robustness/truth.json``   ``{map: {sampling: {n: {k: measures, "sector@k<k>": test}}}}``,
  updated cell by cell (a smaller grid keeps the other cells)
- ``robustness/<run>.json``   ``params``, ``checkpoints`` (``step``, ``grid``, ``cells``:
  ``{sampling: {n: {pca: {k: measures}}}}``, ``sector``: ``{sampling: {k: test}}``),
  ``onsets`` (every cell, over the grid steps) and ``onsets_fine`` (the base cells, over
  every checkpoint): ``{sampling/n/pca/k: {measure: [first, sustained]}}``
- ``figures/4.9/`` (or ``--figures``): ``truth_sampling.png`` (the truth's H1 bars, both samplings),
  ``onset_grid_<sampling>.png`` (H1 onset over the grid steps against k for every n, seeds
  as error bars, one row per PCA, the probe onset dashed), ``base_curves.png`` (the base
  cells along every checkpoint), ``sector.png`` (whole-cloud bar over the longest cut, along
  training), ``order.json`` (the loop / position order, grid and fine), ``summary.json``.

``--replot`` redraws the figures from the json files without recomputing.
"""

from __future__ import annotations

import argparse
import json
import os

# At most one thread per worker process (torch and BLAS would each start one per core).
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_var, "1")
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from jepa_maze_topology import data_dir  # noqa: E402
from jepa_maze_topology.analysis import THRESHOLDS, onset  # noqa: E402
from jepa_maze_topology.data import load_dataset  # noqa: E402
from jepa_maze_topology.env import angle_around, render  # noqa: E402
from jepa_maze_topology.rankme import load_encoder  # noqa: E402
from jepa_maze_topology.robustness import (  # noqa: E402
    N_SECTORS,
    SECTOR_WIDTH,
    cell_measures,
    decode_angle,
    relative_threshold,
    sector_test,
    trajectory_order,
    uniform_positions,
)
from jepa_maze_topology.train import (  # noqa: E402
    TrainConfig,
    load_run,
    split_trajectories,
    train,
)

FORMAT_VERSION = 1
KS = (5, 10, 20, 40)
NS = (250, 500, 1000, 2000)
PCAS = (0, 6, 16)  # 0: no PCA
# Option D of the master: every checkpoint for the base cells (uniform, n = 1000, k = 10 and
# 20, no PCA) and the sector tests; the whole grid on the checkpoints of 4.7, plus step 0 (the
# relative threshold of the local Spearman needs the initialization).
BASE = {"uniform": ((1000,), (0,), (10, 20))}
GRID_STEPS = (0, 13, 22, 62, 175, 1790, 3000)
SECTOR_N = 1000
# Short runs with dense checkpoints around the transient loop of step 22 (4.4, 4.7): sg on the
# pillar and the U, 150 steps, 75 log-spaced checkpoints. Same seeds and settings as 4.3, so
# their first 150 steps are those of the 3000-step runs (up to MPS nondeterminism).
DENSE_MAPS = ("pillar", "u")
DENSE_SEEDS = (0, 1)
DENSE_STEPS = 150
DENSE_CHECKPOINTS = 75
DENSE_SPEC = {"uniform": ((1000,), (0,), (10, 20)), "traj": ((1000,), (0,), (10, 20))}
SECTOR_KS = {"uniform": (10, 20), "traj": (10,)}  # at the grid steps
SECTOR_KS_BASE = {"uniform": (10,)}  # at every other checkpoint
SECTOR_MAPS = ("pillar", "u")
SET_SEED = 0
SAMPLINGS = ("traj", "uniform")
VARIANT_LABEL = {
    "vicreg": "vicreg",
    "none": "sg",
    "none-nosg": "collapsed",
    "svreg-nosg": "svreg",
    "svreg_axis-nosg": "svreg-axis",
}
KEEP = (
    "spearman_global",
    "spearman_local",
    "n_components",
    "h1_ratio",
    "h1_top",
    "h1_count",
    "h0_longest_finite",
)
_SETS: dict[str, dict] = {}


def image_sets(map_dir: Path, fixed: dict, val_fraction: float, n: int) -> dict:
    """Both nested sets of a map: positions, frames, walking distances, state coords, angles.

    ``fit``: the probe's fit half (every other point of the nested order, so each prefix is
    split in two halves spread the same way).
    """
    ds = load_dataset(map_dir)
    n_traj, n_states = ds.frames.shape[:2]
    _, val = split_trajectories(n_traj, val_fraction)
    traj, t = trajectory_order(val, n_states, fixed["traj"], fixed["t"], SET_SEED)
    traj, t = traj[:n], t[:n]
    radius = ds.meta["dynamics"]["radius"]
    pos = {
        "traj": np.asarray(ds.positions[traj, t], dtype=np.float64),
        "uniform": uniform_positions(ds.maze, radius, n, SET_SEED),
    }
    frames = {
        "traj": np.asarray(ds.frames[traj, t]),
        "uniform": render(ds.maze, pos["uniform"], radius, ds.meta["image_size"]),
    }
    graph = ds.walk_graph()
    out = {}
    for s in SAMPLINGS:
        out[s] = {
            "positions": pos[s],
            "frames": frames[s],
            "walk": np.asarray(graph.distances(pos[s]), dtype=np.float64),
            "state": ds.maze.state_coordinates(pos[s]),
            "angles": angle_around(pos[s], ds.maze.center),
            "fit": np.arange(len(pos[s])) % 2 == 0,
        }
    return out


def sets_for(run_dir: Path, n_max: int) -> dict:
    """The image sets of a run's map (cached per process)."""
    run = load_run(run_dir)
    path = run.meta["dataset_path"]
    if path not in _SETS:
        _SETS[path] = image_sets(Path(path), run.fixed, run.meta["config"]["val_fraction"], n_max)
    return _SETS[path]


def full_spec(ks, ns, pcas) -> dict:
    """The whole grid: uniform on k x n x PCA, traj on k x n without PCA."""
    return {"uniform": (tuple(ns), tuple(pcas), tuple(ks)), "traj": (tuple(ns), (0,), tuple(ks))}


def grid_cells(
    x_of, sets: dict, map_name: str, spec: dict, sector_ks: dict = SECTOR_KS
) -> tuple[dict, dict]:
    """Measures of the cells of ``spec`` (``{sampling: (ns, pcas, ks)}``), and the sector
    tests of ``sector_ks`` (``{sampling: ks}``), for clouds ``x_of(sampling)``."""
    cells, sector = {}, {}
    for s in SAMPLINGS:
        x_all = x_of(s)
        st = sets[s]
        if s in spec:
            cells[s] = {}
        ns, pcas, ks = spec.get(s, ((), (), ()))
        for n in ns:
            sub = slice(0, n)
            cells[s][str(n)] = {}
            for pca in pcas:
                cells[s][str(n)][str(pca)] = {}
                for k in ks:
                    m = cell_measures(
                        x_all[sub],
                        st["walk"][sub, sub],
                        st["state"][sub],
                        st["fit"][sub],
                        k,
                        pca or None,
                    )
                    cells[s][str(n)][str(pca)][str(k)] = {
                        **{key: m[key] for key in KEEP},
                        "probe_r2": m["probe_r2"],
                    }
        if map_name in SECTOR_MAPS and s in sector_ks:
            sub = slice(0, SECTOR_N)
            sector[s] = {
                str(k): sector_test(x_all[sub], st["angles"][sub], k) for k in sector_ks[s]
            }
    return cells, sector


def encode(run, step: int, sets: dict, samplings=SAMPLINGS) -> dict:
    """``{sampling: (n, d) float64 embeddings}`` of the sets' frames at checkpoint ``step``."""
    encoder = load_encoder(run, step, sets["traj"]["frames"].shape[-1])
    emb = {}
    with torch.no_grad():  # the encoder scales uint8 frames itself
        for s in samplings:
            f = torch.from_numpy(sets[s]["frames"])
            emb[s] = torch.cat([encoder(f[i : i + 500]) for i in range(0, len(f), 500)])
            emb[s] = emb[s].numpy().astype(np.float64)
    return emb


def _measure(job) -> dict:
    """One checkpoint: the base cells, or the whole grid at a grid step; sector tests."""
    run_dir, step, ks, ns, pcas, grid_steps, dense = job
    torch.set_num_threads(1)
    run = load_run(Path(run_dir))
    sets = sets_for(Path(run_dir), max(ns))
    on_grid = step in grid_steps
    spec, sector_ks = (full_spec(ks, ns, pcas), SECTOR_KS) if on_grid else (BASE, SECTOR_KS_BASE)
    if dense:
        spec, sector_ks = DENSE_SPEC, SECTOR_KS
    emb = encode(run, step, sets)
    cells, sector = grid_cells(lambda s: emb[s], sets, run.meta["config"]["map"], spec, sector_ks)
    out = {"step": step, "grid": on_grid, "cells": cells, "sector": sector}
    if dense:
        out["decoded"] = {
            s: decode_angle(emb[s][:SECTOR_N], sets[s]["angles"][:SECTOR_N]) for s in SAMPLINGS
        }
    return out


def dense_name(map_name: str, seed: int) -> str:
    return f"{map_name}-none-dense-s{seed}"


def train_dense(root: Path) -> None:
    """Train the missing dense runs (MPS when available)."""
    for m in DENSE_MAPS:
        for seed in DENSE_SEEDS:
            name = dense_name(m, seed)
            if (root / "runs" / name / "metrics.json").exists():
                continue
            res = train(
                TrainConfig(
                    map=m,
                    regularizer="none",
                    seed=seed,
                    steps=DENSE_STEPS,
                    n_checkpoints=DENSE_CHECKPOINTS,
                    run_name=name,
                )
            )
            print(
                f"{name}: {len(res.checkpoints)} checkpoints, {res.seconds:.0f} s on {res.device}"
            )


def plot_dense(records: list[dict], truth: dict, path: Path) -> None:
    """Dense runs: H1 ratio, sector test and concordance against the step, step 22 marked."""
    maps = sorted({_map_variant(r)[0] for r in records})
    rows = [
        ("ratio", s, k, f"{s} n={SECTOR_N}: H1 ratio, k={k}")
        for s in SAMPLINGS
        for k in DENSE_SPEC[s][2]
    ]
    rows += [
        ("sector", s, k, f"{s}: longest H1 / longest cut, k={k}")
        for s in SAMPLINGS
        for k in SECTOR_KS[s]
    ]
    rows += [("decoded", s, None, f"{s}: concordance with the true angle") for s in SAMPLINGS]
    fig, axes = plt.subplots(
        len(rows), len(maps), figsize=(5.5 * len(maps), 2.4 * len(rows)), squeeze=False
    )
    for j, m in enumerate(maps):
        for i, (kind, s, k, title) in enumerate(rows):
            ax = axes[i, j]
            for r in (r for r in records if _map_variant(r)[0] == m):
                steps = [max(c["step"], 0.5) for c in r["checkpoints"]]
                if kind == "ratio":
                    ys = [
                        c["cells"][s][str(SECTOR_N)]["0"][str(k)]["h1_ratio"]
                        for c in r["checkpoints"]
                    ]
                    ref = THRESHOLDS["h1_ratio"]
                elif kind == "sector":
                    ys = [
                        c["sector"][s][str(k)]["real"] / c["sector"][s][str(k)]["threshold"]
                        for c in r["checkpoints"]
                    ]
                    ref = 1.0
                else:
                    ys = [(c["decoded"][s] or {}).get("concordance") for c in r["checkpoints"]]
                    ref = None
                ax.plot(
                    steps,
                    [np.nan if y is None else y for y in ys],
                    "o-",
                    ms=2,
                    lw=1,
                    label=f"s{r['config']['seed']}",
                )
            if ref is not None:
                ax.axhline(ref, color="k", lw=0.6, ls=":")
            ax.axvline(22, color="r", lw=0.6, ls="--")
            ax.set(xscale="log", yscale="log" if kind != "decoded" else "linear")
            ax.set_title(f"{m}: {title}", fontsize=8)
        axes[0, j].legend(fontsize=6)
        axes[-1, j].set_xlabel("optimizer step (0 at 0.5); red: step 22")
    _save(fig, path)


def run_dense(root: Path, out: Path, figures: Path, workers: int) -> None:
    """Measure every checkpoint of the dense runs; write their json, figure and summary."""
    (out / "dense").mkdir(exist_ok=True)
    truth = json.loads((out / "truth.json").read_text())
    names = [dense_name(m, s) for m in DENSE_MAPS for s in DENSE_SEEDS]
    records = []
    with ProcessPoolExecutor(workers) as pool:
        for name in names:
            run = load_run(root / "runs" / name)
            jobs = [(str(run.path), st, KS, (2000,), (0,), (), True) for st in run.steps]
            cps = sorted(pool.map(_measure, jobs), key=lambda c: c["step"])
            rec = {"run": name, "config": run.meta["config"], "checkpoints": cps}
            rec["onsets"] = run_onsets(cps, truth[run.meta["config"]["map"]])
            write_json(out / "dense" / f"{name}.json", rec)
            records.append(rec)
            print(f"{name}: {len(cps)} checkpoints", flush=True)
    plot_dense(records, truth, figures / "dense.png")
    summary = {}
    for r in records:
        rows = {}
        for c in r["checkpoints"]:
            if c["step"] < 10 or c["step"] > 60:
                continue
            rows[c["step"]] = {
                **{
                    f"ratio_{s}@k{k}": round(
                        c["cells"][s][str(SECTOR_N)]["0"][str(k)]["h1_ratio"] or 0, 2
                    )
                    for s in SAMPLINGS
                    for k in DENSE_SPEC[s][2]
                },
                **{
                    f"sector_{s}@k{k}": c["sector"][s][str(k)]["significant"]
                    for s in SAMPLINGS
                    for k in SECTOR_KS[s]
                },
                **{
                    f"concordance_{s}": round((c["decoded"][s] or {}).get("concordance", 0), 2)
                    for s in SAMPLINGS
                },
            }
        summary[r["run"]] = {"onsets": r["onsets"], "steps_10_60": rows}
        print(r["run"])
        for st, v in rows.items():
            print(f"  {st}: {v}")
    write_json(figures / "dense_summary.json", summary)


def cell_keys(checkpoints: list[dict]):
    """(sampling, n, pca, k) of every cell measured on all of ``checkpoints``."""
    c0 = checkpoints[0]["cells"]
    for s, by_n in c0.items():
        for n, by_pca in by_n.items():
            for pca, by_k in by_pca.items():
                for k in by_k:
                    if all(k in c["cells"].get(s, {}).get(n, {}).get(pca, {}) for c in checkpoints):
                        yield s, n, pca, k


def run_onsets(checkpoints: list[dict], truth: dict) -> dict:
    """Onsets of every cell over ``checkpoints`` (the first one at step 0): loop (ratio,
    counts), probe, Spearman global, and Spearman local against its relative threshold."""
    cps = checkpoints
    steps = [c["step"] for c in cps]
    if steps[0] != 0:
        raise ValueError("the relative threshold needs the initialization (step 0) first")
    out = {}
    for s, n, pca, k in cell_keys(cps):
        series = [c["cells"][s][n][pca][k] for c in cps]
        tr = truth[s][n][k]
        local_thr = relative_threshold(series[0]["spearman_local"], tr["spearman_local"])
        o = {
            "h1_ratio": onset(steps, [v["h1_ratio"] for v in series], THRESHOLDS["h1_ratio"]),
            "h1_count>=1": onset(steps, [v["h1_count"] for v in series], 1),
            "h1_count>=2": onset(steps, [v["h1_count"] for v in series], 2),
            "probe_r2": onset(steps, [v["probe_r2"] for v in series], THRESHOLDS["probe_r2"]),
            "spearman_global": onset(
                steps, [v["spearman_global"] for v in series], THRESHOLDS["spearman_global"]
            ),
            "spearman_local_rel": onset(steps, [v["spearman_local"] for v in series], local_thr),
        }
        out[f"{s}/{n}/{pca}/{k}"] = {m: list(v) for m, v in o.items()}
        out[f"{s}/{n}/{pca}/{k}"]["spearman_local_threshold"] = local_thr
    return out


def merge_cells(old: dict, new: dict) -> dict:
    """``old`` updated by ``new`` down to the leaves (a cell is a dict with no dict value).

    A run on a smaller grid refreshes its own cells of ``truth.json`` and keeps the others.
    """
    out = dict(old)
    for key, value in new.items():
        nested = isinstance(value, dict) and any(isinstance(v, dict) for v in value.values())
        if nested and isinstance(out.get(key), dict):
            out[key] = merge_cells(out[key], value)
        else:
            out[key] = value
    return out


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.rename(path)


def measure_truth(maps: list[str], ks, ns) -> dict:
    """The truth (true state coordinates) of both sets of every map, on the k x n grid."""
    out = {}
    for m in maps:
        run_dir = next(
            d for d in sorted((data_dir() / "runs").iterdir()) if d.name.startswith(f"{m}-")
        )
        sets = sets_for(run_dir, max(ns))
        cells, sector = grid_cells(
            lambda s, sets=sets: sets[s]["state"], sets, m, full_spec(ks, ns, (0,))
        )
        out[m] = {}
        for s in SAMPLINGS:
            out[m][s] = {n: {k: v for k, v in cells[s][n]["0"].items()} for n in cells[s]}
            for k, test in sector.get(s, {}).items():
                out[m][s][str(SECTOR_N)][f"sector@k{k}"] = test
    return out


def _map_variant(record: dict) -> tuple[str, str]:
    cfg = record["config"]
    return cfg["map"], cfg["regularizer"] + ("" if cfg["stop_grad"] else "-nosg")


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    tmp = path.with_name(f".{path.name}.tmp.png")
    fig.savefig(tmp, dpi=100)
    plt.close(fig)
    tmp.rename(path)


def plot_truth(truth: dict, path: Path) -> None:
    maps = list(truth)
    fig, axes = plt.subplots(len(SAMPLINGS), len(maps), figsize=(4.2 * len(maps), 6.5))
    axes = np.atleast_2d(axes).reshape(len(SAMPLINGS), len(maps))
    for j, m in enumerate(maps):
        for i, s in enumerate(SAMPLINGS):
            ax = axes[i, j]
            for c, n in enumerate(truth[m][s]):
                ks = [k for k in truth[m][s][n] if not k.startswith("sector")]
                kk = [int(k) for k in ks]
                tops = [truth[m][s][n][k]["h1_top"] for k in ks]
                for b, mk in ((0, "o-"), (1, "s--"), (2, "^:")):
                    ax.plot(
                        kk,
                        [t[b] if len(t) > b else 0.0 for t in tops],
                        mk,
                        color=f"C{c}",
                        ms=4,
                        lw=1,
                        label=f"n={n}" if b == 0 else None,
                    )
            ax.set(xscale="log", xticks=[5, 10, 20, 40], xticklabels=["5", "10", "20", "40"])
            ax.set_title(f"truth {m}, {s}: H1 bars 1 (o) 2 (s) 3 (^)", fontsize=9)
            ax.set_xlabel("k")
        axes[0, j].legend(fontsize=7)
    _save(fig, path)


NEVER = 6000  # drawn above the last step (3000) for "never reached"


def plot_onset_grid(records: list[dict], measure: str, sampling: str, path: Path) -> None:
    """Onset (sustained) of ``measure`` against k, one line per n, seeds as error bars."""
    groups = sorted({_map_variant(r) for r in records})
    pcas = sorted(
        {
            int(p)
            for r in records
            for by_pca in r["checkpoints"][0]["cells"][sampling].values()
            for p in by_pca
        }
    )
    fig, axes = plt.subplots(
        len(pcas), len(groups), figsize=(4 * len(groups), 3.2 * len(pcas)), squeeze=False
    )
    for j, (m, v) in enumerate(groups):
        recs = [r for r in records if _map_variant(r) == (m, v)]
        for i, pca in enumerate(pcas):
            ax = axes[i, j]
            ns = list(recs[0]["checkpoints"][0]["cells"][sampling])
            for c, n in enumerate(ns):
                ks = list(recs[0]["checkpoints"][0]["cells"][sampling][n][str(pca)])
                x = np.array([int(k) for k in ks], dtype=float) * (1 + 0.04 * (c - 1.5))
                vals = np.array(
                    [
                        [
                            (r["onsets"][f"{sampling}/{n}/{pca}/{k}"][measure][1] or NEVER)
                            for k in ks
                        ]
                        for r in recs
                    ],
                    dtype=float,
                )
                vals = np.maximum(vals, 0.5)
                lo, hi = vals.min(axis=0), vals.max(axis=0)
                mid = np.exp(np.log(vals).mean(axis=0))
                ax.errorbar(
                    x,
                    mid,
                    yerr=[np.maximum(mid - lo, 0), np.maximum(hi - mid, 0)],
                    fmt="o-",
                    color=f"C{c}",
                    ms=4,
                    lw=1,
                    capsize=2,
                    label=f"n={n}",
                )
                probe = [
                    r["onsets"][f"{sampling}/{n}/{pca}/{ks[0]}"]["probe_r2"][1] or NEVER
                    for r in recs
                ]
                ax.axhline(max(min(probe), 0.5), color=f"C{c}", lw=0.7, ls="--")
            ax.axhline(NEVER, color="k", lw=0.5, ls=":")
            ax.set(
                xscale="log",
                yscale="log",
                xticks=[5, 10, 20, 40],
                xticklabels=["5", "10", "20", "40"],
                ylim=(0.3, NEVER * 1.6),
            )
            pca_label = "no PCA" if pca == 0 else f"PCA {pca}"
            ax.set_title(f"{m} {VARIANT_LABEL.get(v, v)}, {pca_label}", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{measure} onset (held), never = {NEVER}")
            if i == len(pcas) - 1:
                ax.set_xlabel("k (dashed: probe onset, earliest seed)")
        axes[0, j].legend(fontsize=6)
    fig.suptitle(f"{sampling} sampling: {measure} sustained onset; bars = range over seeds")
    _save(fig, path)


def plot_base(records: list[dict], truth: dict, path: Path) -> None:
    """Base cells along every checkpoint: H1 ratio (k = 10, 20) and the probe, per map."""
    ((s, ((n,), (pca,), ks)),) = BASE.items()
    maps = sorted({_map_variant(r)[0] for r in records})
    rows = [("h1_ratio", k) for k in ks] + [("probe_r2", ks[0])]
    fig, axes = plt.subplots(
        len(rows), len(maps), figsize=(5.5 * len(maps), 2.8 * len(rows)), squeeze=False
    )
    variants = list(VARIANT_LABEL)
    for j, m in enumerate(maps):
        for i, (key, k) in enumerate(rows):
            ax = axes[i, j]
            for r in (r for r in records if _map_variant(r)[0] == m):
                v = _map_variant(r)[1]
                steps = [max(c["step"], 0.5) for c in r["checkpoints"]]
                ys = [c["cells"][s][str(n)][str(pca)][str(k)][key] for c in r["checkpoints"]]
                ax.plot(
                    steps,
                    [np.nan if y is None else y for y in ys],
                    color=f"C{variants.index(v)}",
                    ls="-" if r["config"]["seed"] == 0 else "--",
                    lw=1.2,
                    label=f"{VARIANT_LABEL.get(v, v)} s{r['config']['seed']}",
                )
            ax.axhline(THRESHOLDS[key], color="k", lw=0.6, ls=":")
            t = truth[m][s][str(n)][str(k)][key]
            if key == "h1_ratio" and t is not None:
                ax.axhline(t, color="0.5", lw=0.8, ls="-.", label="truth")
            ax.set(xscale="log", yscale="log" if key == "h1_ratio" else "linear")
            ax.set_title(
                f"{m}, {s} n={n}: {key}" + (f", k={k}" if key != "probe_r2" else ""), fontsize=9
            )
        axes[0, j].legend(fontsize=6)
        axes[-1, j].set_xlabel("optimizer step (0 at 0.5)")
    _save(fig, path)


def plot_sector(records: list[dict], truth: dict, path: Path) -> None:
    recs = [r for r in records if r["checkpoints"][0]["sector"]]
    if not recs:
        return
    panels = [(s, k) for s in SAMPLINGS for k in SECTOR_KS[s]]
    maps = sorted({_map_variant(r)[0] for r in recs})
    fig, axes = plt.subplots(
        len(panels), len(maps), figsize=(6 * len(maps), 3 * len(panels)), squeeze=False
    )
    variants = list(VARIANT_LABEL)
    for j, m in enumerate(maps):
        for i, (s, k) in enumerate(panels):
            ax = axes[i, j]
            for r in (r for r in recs if _map_variant(r)[0] == m):
                v = _map_variant(r)[1]
                cps = [c for c in r["checkpoints"] if str(k) in c["sector"].get(s, {})]
                steps = [max(c["step"], 0.5) for c in cps]
                ratio = [
                    c["sector"][s][str(k)]["real"] / c["sector"][s][str(k)]["threshold"]
                    for c in cps
                ]
                ax.plot(
                    steps,
                    ratio,
                    marker="o" if len(cps) < len(r["checkpoints"]) else None,
                    ms=3,
                    color=f"C{variants.index(v)}",
                    ls="-" if r["config"]["seed"] == 0 else "--",
                    lw=1.2,
                    label=f"{VARIANT_LABEL.get(v, v)} s{r['config']['seed']}",
                )
            t = truth[m][s][str(SECTOR_N)][f"sector@k{k}"]
            ax.axhline(t["real"] / t["threshold"], color="0.5", ls="-.", lw=0.8, label="truth")
            ax.axhline(1.0, color="k", ls=":", lw=0.6)
            ax.set(xscale="log", yscale="log")
            ax.set_title(
                f"{m}, {s}, n={SECTOR_N}, k={k}: longest H1 / longest over "
                f"{N_SECTORS} cuts of {np.degrees(SECTOR_WIDTH):.0f} deg",
                fontsize=8,
            )
        axes[0, j].legend(fontsize=6)
        axes[-1, j].set_xlabel("optimizer step (0 at 0.5)")
    _save(fig, path)


def order_summary(records: list[dict], key: str = "onsets") -> dict:
    """Over every cell: does the loop come after the position probe? (sustained onsets)

    For each run and cell with a sustained loop (H1 ratio >= 2), ``before`` counts the cells
    where it comes strictly before the probe; ``never_probe`` where the probe never holds.
    """
    out = {}
    for r in records:
        loops, before, same, after, cells = 0, 0, 0, 0, 0
        for o in r[key].values():
            cells += 1
            loop, probe = o["h1_ratio"][1], o["probe_r2"][1]
            if loop is None:
                continue
            loops += 1
            if probe is None or loop < probe:
                before += 1
            elif loop == probe:
                same += 1
            else:
                after += 1
        out[r["run"]] = {
            "cells": cells,
            "loop_held": loops,
            "loop_before_probe": before,
            "loop_same_step": same,
            "loop_after_probe": after,
        }
    return out


def sector_summary(records: list[dict]) -> dict:
    """Steps where the whole-cloud bar beats every cut, per run, sampling and k."""
    out = {}
    for r in records:
        if not r["checkpoints"][0]["sector"]:
            continue
        out[r["run"]] = {}
        for s in SAMPLINGS:
            for k in SECTOR_KS[s]:
                cps = [c for c in r["checkpoints"] if str(k) in c["sector"].get(s, {})]
                sig = [c["step"] for c in cps if c["sector"][s][str(k)]["significant"]]
                steps = [c["step"] for c in cps]
                vals = [c["sector"][s][str(k)]["significant"] for c in cps]
                first, held = onset(steps, [float(v) for v in vals], 1.0)
                out[r["run"]][f"{s}@k{k}"] = {
                    "significant_steps": sig,
                    "first": first,
                    "held": held,
                }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", default=None, help="run names (default: all)")
    parser.add_argument("--ks", nargs="+", type=int, default=list(KS))
    parser.add_argument("--ns", nargs="+", type=int, default=list(NS))
    parser.add_argument("--pcas", nargs="+", type=int, default=list(PCAS), help="0: no PCA")
    parser.add_argument("--maps", nargs="+", default=None, help="truth maps (default: of runs)")
    parser.add_argument("--workers", type=int, default=min(2, os.cpu_count() or 1))
    parser.add_argument("--replot", action="store_true", help="figures from the json only")
    parser.add_argument("--truth-only", action="store_true")
    parser.add_argument("--train-dense", action="store_true", help="train the dense runs (MPS)")
    parser.add_argument("--dense", action="store_true", help="measure the dense runs")
    parser.add_argument("--figures", type=Path, default=None, help="default: figures/4.9")
    args = parser.parse_args()
    root = data_dir()
    out = root / "robustness"
    figures = args.figures or root / "figures" / "4.9"
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    if args.train_dense:
        train_dense(root)
        return
    if args.dense:
        run_dense(root, out, figures, args.workers)
        return
    names = args.runs or sorted(
        p.name
        for p in (root / "runs").iterdir()
        if (p / "metrics.json").exists() and "-dense-" not in p.name
    )
    ks, ns, pcas = tuple(args.ks), tuple(args.ns), tuple(args.pcas)
    if not args.replot:
        maps = args.maps or sorted(
            {load_run(root / "runs" / n).meta["config"]["map"] for n in names}
        )
        truth = measure_truth(maps, ks, ns)
        old = json.loads((out / "truth.json").read_text()) if (out / "truth.json").exists() else {}
        write_json(out / "truth.json", merge_cells(old, truth))
        for m in maps:
            for s in SAMPLINGS:
                for n in truth[m][s]:
                    row = [
                        f"k={k}: {v['h1_top'][0]:.2f}/{v['h1_top'][1]:.2f} c{v['h1_count']}"
                        for k, v in truth[m][s][n].items()
                        if not k.startswith("sector")
                    ]
                    sec = [
                        f"{k}: {v['real']:.2f} vs {v['threshold']:.2f}"
                        for k, v in truth[m][s][n].items()
                        if k.startswith("sector")
                    ]
                    print(f"truth {m} {s} n={n}: " + "; ".join(row + sec))
        if not args.truth_only:
            with ProcessPoolExecutor(args.workers) as pool:
                for name in names:
                    run = load_run(root / "runs" / name)
                    grid = tuple(st for st in GRID_STEPS if st in run.steps)
                    jobs = [(str(run.path), st, ks, ns, pcas, grid, False) for st in run.steps]
                    cps = sorted(pool.map(_measure, jobs), key=lambda c: c["step"])
                    rec = {
                        "format_version": FORMAT_VERSION,
                        "run": name,
                        "config": run.meta["config"],
                        "params": {
                            "ks": list(ks),
                            "ns": list(ns),
                            "pcas": list(pcas),
                            "sector_n": SECTOR_N,
                            "sector_ks": SECTOR_KS,
                            "sector_ks_base": SECTOR_KS_BASE,
                            "n_sectors": N_SECTORS,
                            "sector_width_deg": float(np.degrees(SECTOR_WIDTH)),
                            "set_seed": SET_SEED,
                            "base": BASE,
                            "grid_steps": list(grid),
                        },
                        "thresholds": THRESHOLDS,
                        "checkpoints": cps,
                    }
                    tr = truth[run.meta["config"]["map"]]
                    rec["onsets"] = run_onsets([c for c in cps if c["grid"]], tr)
                    rec["onsets_fine"] = run_onsets(cps, tr)
                    write_json(out / f"{name}.json", rec)
                    print(f"{name}: {len(cps)} checkpoints", flush=True)
    truth = json.loads((out / "truth.json").read_text())
    records = [
        json.loads((out / f"{n}.json").read_text()) for n in names if (out / f"{n}.json").exists()
    ]
    plot_truth(truth, figures / "truth_sampling.png")
    if records:
        for s in SAMPLINGS:
            plot_onset_grid(records, "h1_ratio", s, figures / f"onset_grid_{s}.png")
        plot_sector(records, truth, figures / "sector.png")
        plot_base(records, truth, figures / "base_curves.png")
        order = order_summary(records)
        order_fine = order_summary(records, "onsets_fine")
        write_json(figures / "order.json", {"grid": order, "fine": order_fine})
        write_json(
            figures / "summary.json",
            {
                "order": order,
                "order_fine": order_fine,
                "onsets_fine": {r["run"]: r["onsets_fine"] for r in records},
                "sector": sector_summary(records),
                "onsets": {r["run"]: r["onsets"] for r in records},
            },
        )
        for run, o in order.items():
            print(run, "grid", o, "fine", order_fine[run])
            fine = records[[r["run"] for r in records].index(run)]["onsets_fine"]
            for cell, v in fine.items():
                print(
                    f"  {cell}: loop {v['h1_ratio']} probe {v['probe_r2']}"
                    f" local {v['spearman_local_rel']} global {v['spearman_global']}"
                )
    print(f"robustness in {out}; figures in {figures}")


if __name__ == "__main__":
    main()
