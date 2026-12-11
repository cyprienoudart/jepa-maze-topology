"""Is the latent loop around the pillar real, twisted or glued? Sector nulls of 4.13.

    uv run python scripts/intrinsic.py [--runs pillar-svreg-nosg-w100-s0 ...] [--workers 2]
        [--steps 22 3000] [--replot]

On the uniform image set of 4.9 (n = 1000, the same images for every run), each checkpoint is
re-encoded on the CPU and measured with :mod:`jepa_maze_topology.intrinsic`:

- ``pca@<d>/k<k>``  the sector null of 4.9 on the first ``d`` principal components (2, 3), at
  k = 10 and 20;
- ``pullback/k10``  the sector null of the pullback distance (true 10-NN graph, latent edges);
- ``shortcuts``     share of the latent 10-NN and 20-NN edges, and of the latent nearest
  neighbors, farther on foot than 3 times the true 10-NN spacing;
- ``reading``       loop / twisted / glued / unexplained / no ring (:func:`~jepa_maze_topology
  .intrinsic.reading`), with the latent kNN sector test of ``scripts/robustness.py`` at k = 10.

SVReg runs (``FULL_VARIANTS``) at every checkpoint, the others at ``--steps``. The latent kNN
sector test, probe and Spearman onsets are read from ``robustness/<run>.json``
(``scripts/robustness.py`` must have run on the same runs). The truth (true state
coordinates) is measured the same way, once per map.

Output under ``$JEPA_MAZE_TOPOLOGY_DATA``: ``intrinsic/<run>.json``, ``intrinsic/truth.json``;
``figures/4.13/``: ``sector.png`` (latent kNN sector margin along training, one panel per
method, pillar and U), ``intrinsic.png`` (PCA and pullback margins, shortcuts, along SVReg
training, sg and vicreg at their steps), ``summary.json`` (onsets per method: sector nulls
against the probe and the global Spearman; readings).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robustness as rb  # noqa: E402  (scripts/robustness.py: image sets, encoding, onsets)

from jepa_maze_topology import data_dir  # noqa: E402
from jepa_maze_topology.analysis import THRESHOLDS, onset  # noqa: E402
from jepa_maze_topology.intrinsic import (  # noqa: E402
    SHORTCUT_FACTOR,
    margin,
    pca_sector_test,
    pullback_sector_test,
    reading,
    shortcuts,
    walk_scale,
)
from jepa_maze_topology.train import load_run  # noqa: E402

SAMPLING = "uniform"
N = rb.SECTOR_N
PCA_AXES = (2, 3)
PCA_KS = (10, 20)
PULLBACK_K = 10
SHORTCUT_KS = (10, 20)
LATENT_K = "10"  # the latent kNN sector test read from robustness/<run>.json
FULL_VARIANTS = ("svreg-nosg", "svreg_axis-nosg")
STEPS = (22, 3000)
RUNS = [
    f"{m}-{v}-s{s}"
    for v in ("svreg-nosg-w100", "svreg_axis-nosg-w100", "none", "vicreg")
    for m in ("pillar", "u")
    for s in (0, 1)
]
METHODS = ("none", "vicreg", "svreg-nosg", "svreg_axis-nosg")


def measure(z: np.ndarray, st: dict, tau: float) -> dict:
    """The intrinsic measures of one cloud ``z`` of the set ``st``."""
    z, state, angles, walk = z[:N], st["state"][:N], st["angles"][:N], st["walk"][:N, :N]
    return {
        **{f"pca@{d}/k{k}": pca_sector_test(z, angles, k, d) for d in PCA_AXES for k in PCA_KS},
        f"pullback/k{PULLBACK_K}": pullback_sector_test(z, state, angles, PULLBACK_K),
        "shortcuts": shortcuts(z, walk, SHORTCUT_KS, tau),
    }


def tau_of(st: dict) -> float:
    return SHORTCUT_FACTOR * walk_scale(st["state"][:N], st["walk"][:N, :N])


def _measure(job) -> dict:
    run_dir, step = job
    torch.set_num_threads(1)
    run = load_run(Path(run_dir))
    sets = rb.sets_for(Path(run_dir), N)
    z = rb.encode(run, step, sets, (SAMPLING,))[SAMPLING]
    return {"step": step, **measure(z, sets[SAMPLING], tau_of(sets[SAMPLING]))}


def variant(cfg: dict) -> str:
    return cfg["regularizer"] + ("" if cfg["stop_grad"] else "-nosg")


def add_readings(rec: dict, latent: dict) -> None:
    """``reading`` of every checkpoint, with the latent kNN sector test at k = 10."""
    by_step = {c["step"]: c["sector"][SAMPLING][LATENT_K] for c in latent["checkpoints"]}
    for c in rec["checkpoints"]:
        c["latent"] = by_step[c["step"]]
        c["reading"] = reading(c["latent"], c[f"pullback/k{PULLBACK_K}"], c["shortcuts"])


def held(steps: list[int], tests: list[dict]) -> list:
    """``[first, sustained]`` step where the sector null is significant (hold 2, as 4.9)."""
    return list(onset(steps, [float(t["significant"]) for t in tests], 1.0))


def method_summary(records: list[dict], latent: dict) -> dict:
    """Per run: onsets of the sector nulls (latent kNN, PCA, pullback) against the probe and
    the global Spearman (base cell of 4.9), the readings and the margins."""
    out = {}
    for name, lat in latent.items():
        cps = lat["checkpoints"]
        steps = [c["step"] for c in cps]
        base = lat["onsets_fine"][f"{SAMPLING}/{N}/0/{LATENT_K}"]
        row = {
            "map": lat["config"]["map"],
            "variant": variant(lat["config"]),
            "seed": lat["config"]["seed"],
            "probe_r2": base["probe_r2"],
            "spearman_global": base["spearman_global"],
            "h1_ratio": base["h1_ratio"],
            "latent_sector": held(steps, [c["sector"][SAMPLING][LATENT_K] for c in cps]),
            "latent_margin_last": margin(cps[-1]["sector"][SAMPLING][LATENT_K]),
        }
        rec = records.get(name)
        if rec:
            rs = [c["step"] for c in rec["checkpoints"]]
            keys = [k for k in rec["checkpoints"][0] if k.startswith(("pca@", "pullback/"))]
            if len(rs) == len(steps):
                row.update({k: held(rs, [c[k] for c in rec["checkpoints"]]) for k in keys})
            row["at"] = {
                c["step"]: {
                    "reading": c["reading"],
                    "latent_margin": round(margin(c["latent"]), 3),
                    **{k: round(margin(c[k]), 3) for k in keys},
                    **{f"shortcut_{k}": round(v, 4) for k, v in c["shortcuts"].items()},
                }
                for c in rec["checkpoints"]
                if c["step"] in (0, *STEPS) or len(rs) != len(steps)
            }
            row["readings"] = {
                r: sum(c["reading"] == r for c in rec["checkpoints"])
                for r in sorted({c["reading"] for c in rec["checkpoints"]})
            }
        out[name] = row
    return out


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    tmp = path.with_name(f".{path.name}.tmp.png")
    fig.savefig(tmp, dpi=100)
    plt.close(fig)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp.rename(path)


def _style(cfg: dict) -> dict:
    return {
        "color": "C0" if cfg["map"] == "pillar" else "C3",
        "ls": "-" if cfg["seed"] == 0 else "--",
        "lw": 1.2,
        "label": f"{cfg['map']} s{cfg['seed']}",
    }


def plot_sector(latent: dict, truth_rb: dict, path: Path) -> None:
    """Latent kNN sector margin along training, one panel per method, pillar and U."""
    fig, axes = plt.subplots(1, len(METHODS), figsize=(4.6 * len(METHODS), 3.6), sharey=True)
    for ax, v in zip(axes, METHODS, strict=True):
        for lat in (r for r in latent.values() if variant(r["config"]) == v):
            cps = lat["checkpoints"]
            ax.plot(
                [max(c["step"], 0.5) for c in cps],
                [margin(c["sector"][SAMPLING][LATENT_K]) for c in cps],
                **_style(lat["config"]),
            )
        for m, color in (("pillar", "C0"), ("u", "C3")):
            t = truth_rb.get(m, {}).get(SAMPLING, {}).get(str(N), {}).get(f"sector@k{LATENT_K}")
            if t:
                ax.axhline(margin(t), color=color, lw=0.7, ls="-.", label=f"truth {m}")
        ax.axhline(1.0, color="k", lw=0.6, ls=":")
        ax.set(xscale="log", yscale="log", xlabel="optimizer step (0 at 0.5)")
        ax.set_title(f"{rb.VARIANT_LABEL.get(v, v)}: longest H1 / longest of 12 cuts", fontsize=9)
    axes[0].set_ylabel(f"{SAMPLING} n={N} k={LATENT_K}: margin (1 = null)")
    axes[0].legend(fontsize=7)
    _save(fig, path)


def plot_intrinsic(records: dict, truth: dict, path: Path) -> None:
    """PCA and pullback margins and shortcuts: lines along SVReg training, dots for the
    methods measured at a few steps, one column per method."""
    keys = [f"pca@{d}/k{k}" for d in PCA_AXES for k in PCA_KS] + [f"pullback/k{PULLBACK_K}"]
    rows = [*keys, "shortcuts"]
    fig, axes = plt.subplots(
        len(rows), len(METHODS), figsize=(4.4 * len(METHODS), 2.3 * len(rows)), squeeze=False
    )
    for j, v in enumerate(METHODS):
        for rec in (r for r in records.values() if variant(r["config"]) == v):
            cps = rec["checkpoints"]
            steps = [max(c["step"], 0.5) for c in cps]
            st = _style(rec["config"])
            mk = {"marker": "o", "ms": 3} if len(cps) < 5 else {}
            for i, key in enumerate(keys):
                axes[i, j].plot(steps, [margin(c[key]) for c in cps], **st, **mk)
            axes[-1, j].plot(steps, [c["shortcuts"]["nn"] for c in cps], **st, **mk)
            axes[-1, j].plot(
                steps,
                [c["shortcuts"]["knn@10"] for c in cps],
                **{**st, "lw": 0.6, "label": None},
                **mk,
            )
        for i, key in enumerate(keys):
            ax = axes[i, j]
            for m, color in (("pillar", "C0"), ("u", "C3")):
                if m in truth:
                    ax.axhline(margin(truth[m][key]), color=color, lw=0.7, ls="-.")
            ax.axhline(1.0, color="k", lw=0.6, ls=":")
            ax.axhline(2.0, color="0.6", lw=0.6, ls=":")
            ax.set(xscale="log", yscale="log")
            ax.set_title(f"{rb.VARIANT_LABEL.get(v, v)}: {key} margin", fontsize=8)
        axes[-1, j].axhline(0.01, color="k", lw=0.6, ls=":")
        axes[-1, j].set(xscale="log", xlabel="optimizer step (0 at 0.5)")
        axes[-1, j].set_title("far nearest neighbor (thick), far 10-NN edges (thin)", fontsize=8)
        axes[0, j].legend(fontsize=6)
    _save(fig, path)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rb.write_json(path, obj)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", default=RUNS)
    parser.add_argument("--steps", nargs="+", type=int, default=list(STEPS))
    parser.add_argument("--workers", type=int, default=min(2, os.cpu_count() or 1))
    parser.add_argument("--replot", action="store_true", help="figures from the json only")
    args = parser.parse_args()
    root = data_dir()
    out = root / "intrinsic"
    figures = root / "figures" / "4.13"
    latent = {n: json.loads((root / "robustness" / f"{n}.json").read_text()) for n in args.runs}
    if not args.replot:
        truth = {}
        for name in args.runs:
            m = latent[name]["config"]["map"]
            if m not in truth:
                st = rb.sets_for(root / "runs" / name, N)[SAMPLING]
                truth[m] = measure(st["state"], st, tau_of(st))
                print(f"truth {m}: " + json.dumps(_brief(truth[m])), flush=True)
        write_json(out / "truth.json", truth)
        with ProcessPoolExecutor(args.workers) as pool:
            for name in args.runs:
                run = load_run(root / "runs" / name)
                full = variant(run.meta["config"]) in FULL_VARIANTS
                steps = run.steps if full else [s for s in args.steps if s in run.steps]
                cps = sorted(
                    pool.map(_measure, [(str(run.path), s) for s in steps]),
                    key=lambda c: c["step"],
                )
                rec = {"run": name, "config": run.meta["config"], "checkpoints": cps}
                add_readings(rec, latent[name])
                write_json(out / f"{name}.json", rec)
                print(f"{name}: {len(cps)} checkpoints", flush=True)
    truth = json.loads((out / "truth.json").read_text())
    records = {
        n: json.loads((out / f"{n}.json").read_text())
        for n in args.runs
        if (out / f"{n}.json").exists()
    }
    truth_rb = json.loads((root / "robustness" / "truth.json").read_text())
    plot_sector(latent, truth_rb, figures / "sector.png")
    plot_intrinsic(records, truth, figures / "intrinsic.png")
    summary = {
        "thresholds": {**THRESHOLDS, "shortcut_factor": SHORTCUT_FACTOR},
        "truth": {m: _brief(t) for m, t in truth.items()},
        "runs": method_summary(records, latent),
    }
    write_json(figures / "summary.json", summary)
    for name, row in summary["runs"].items():
        print(name, json.dumps({k: v for k, v in row.items() if k != "at"}))
        for step, a in row.get("at", {}).items():
            print(f"  {step}: {json.dumps(a)}")
    print(f"intrinsic in {out}; figures in {figures}")


def _brief(m: dict) -> dict:
    """Margins and shortcut shares of one measured cloud."""
    return {
        **{k: round(margin(v), 3) for k, v in m.items() if k != "shortcuts"},
        **{k: round(v, 4) for k, v in m["shortcuts"].items()},
    }


if __name__ == "__main__":
    main()
