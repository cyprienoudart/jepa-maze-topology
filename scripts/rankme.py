"""Is a high RankMe necessary for a good position probe? Every checkpoint of every run.

    uv run python scripts/rankme.py [--runs pillar-vicreg-s0 ...] [--sample-runs ...]
        [--sample-steps 0 37 3000] [--pool 5000] [--repeats 5] [--figures DIR]

For each checkpoint of the runs of ``$JEPA_MAZE_TOPOLOGY_DATA/runs/`` (all by default), on the
saved embeddings of the fixed set: every rank definition of
:func:`jepa_maze_topology.rankme.rank_measures`, the position probe R^2 saved at training
time, the probe restricted to the top-k principal axes, and RankMe of subsets of the fixed set.
Then, for the sample runs and steps, the encoder is reloaded from ``step_<s>.pt`` and a pool of
``--pool`` frames drawn from the whole dataset is embedded on the CPU, for RankMe against the
number of samples up to the pool.

Outputs in ``$JEPA_MAZE_TOPOLOGY_DATA/figures/4.6/``:

- ``rankme.json``       every measure per checkpoint, the sample-size study, the summary
- ``scatter.png``       RankMe against probe R^2, colored by run and by step, with the
  necessity envelope of each method (best R^2 reached at or below each rank)
- ``definitions.png``   the other rank definitions against probe R^2, Spearman per panel
- ``sample_size.png``   RankMe against the number of samples, relative to the full pool
- ``pc_probe.png``      probe R^2 on the top-k principal axes, against k
- the summary is also printed. Every comparison with the probe (Spearman, necessity checks,
  envelopes) is made within one method (regularizer), never across methods (Garrido et al.).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from jepa_maze_topology import data_dir  # noqa: E402
from jepa_maze_topology.analysis import RANKME_EPS  # noqa: E402
from jepa_maze_topology.data import load_dataset  # noqa: E402
from jepa_maze_topology.rankme import (  # noqa: E402
    load_encoder,
    min_rank_reaching,
    necessity_envelope,
    pc_probe_r2,
    rank_measures,
    subsample_rankme,
)
from jepa_maze_topology.train import load_run  # noqa: E402

# Short names of the variants, as in scripts/track.py: what each one does to the latent.
VARIANT_LABEL = {"vicreg": "vicreg", "none": "sg", "none-nosg": "collapsed"}
DEFINITIONS = (
    "rankme_raw",
    "rankme_zscore",
    "participation_ratio",
    "var_rank90",
    "var_rank99",
    "threshold_rank",
)
PC_KS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
FIXED_SIZES = (125, 250, 500, 1000)
POOL_SIZES = (125, 250, 500, 1000, 2000, 5000, 10000, 20000)
GOOD_R2 = 0.9
LOW_R2 = 0.5
CEILING = 28.0  # RankMe "at the ceiling" of a 32-dimensional latent


def variant_of(cfg: dict) -> str:
    return cfg["regularizer"] + ("" if cfg["stop_grad"] else "-nosg")


def measure_run(run_dir: Path) -> dict:
    run = load_run(run_dir)
    cfg = run.meta["config"]
    pos, fit = run.fixed["positions"], run.fixed["probe_fit"]
    cps = []
    for step in run.steps:
        c = run.checkpoint(step)
        emb = c["embeddings"]
        rec = {
            "step": step,
            "std": float(emb.std(axis=0).mean()),
            "probe_r2": float(c["probe_r2"]),
            **rank_measures(emb),
            "pc_probe_r2": {str(k): v for k, v in pc_probe_r2(emb, pos, fit, list(PC_KS)).items()},
            "subsample_rankme": {
                str(n): v for n, v in subsample_rankme(emb, list(FIXED_SIZES)).items()
            },
        }
        cps.append(rec)
    return {
        "run": run_dir.name,
        "map": cfg["map"],
        "variant": variant_of(cfg),
        "seed": cfg["seed"],
        "checkpoints": cps,
    }


def sample_size_study(run_dir: Path, steps: list[int], pool: int, repeats: int) -> list[dict]:
    """RankMe against the number of samples, on ``pool`` frames embedded afresh."""
    run = load_run(run_dir)
    ds = load_dataset(Path(run.meta["dataset_path"]))
    frames = np.asarray(ds.frames).reshape(-1, *ds.frames.shape[-2:])
    idx = np.sort(np.random.default_rng(0).choice(len(frames), min(pool, len(frames)), False))
    pool_frames = torch.from_numpy(np.ascontiguousarray(frames[idx]))
    sizes = [n for n in POOL_SIZES if n < len(idx)] + [len(idx)]
    out = []
    for step in steps:
        encoder = load_encoder(run, step, ds.meta["image_size"])
        with torch.no_grad():
            emb = np.concatenate(
                [encoder(pool_frames[i : i + 500]).numpy() for i in range(0, len(idx), 500)]
            )
        sub = subsample_rankme(emb, sizes, repeats)
        out.append(
            {
                "run": run_dir.name,
                "step": step,
                "pool": len(idx),
                "rankme": {str(n): v for n, v in sub.items()},
            }
        )
    return out


def _spearman(a, b) -> float | None:
    """Spearman correlation; ``None`` when one side is constant (undefined, e.g. the
    threshold rank, which stays at the full dimension)."""
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b).statistic)


def _column(records: list[dict], key: str, variant: str | None = None) -> np.ndarray:
    return np.array(
        [
            c[key]
            for r in records
            if variant is None or r["variant"] == variant
            for c in r["checkpoints"]
        ],
        dtype=np.float64,
    )


def _method_summary(records: list[dict], variant: str) -> dict:
    """Necessity checks within one method (RankMe is only compared inside a method)."""
    rk, r2 = _column(records, "rankme", variant), _column(records, "probe_r2", variant)
    ceiling = r2[rk >= CEILING]
    trained = [c for r in records if r["variant"] == variant for c in r["checkpoints"] if c["step"]]
    return {
        "n_checkpoints": int(len(rk)),
        "spearman_rankme_without_step0": _spearman(
            [c["rankme"] for c in trained], [c["probe_r2"] for c in trained]
        ),
        "rankme_min": float(rk.min()),
        # null when no checkpoint of the method reaches the R^2
        f"min_rankme_with_r2_ge_{GOOD_R2}": None
        if math.isnan(lowest := min_rank_reaching(rk, r2, GOOD_R2))
        else lowest,
        f"share_below_10_with_r2_ge_{GOOD_R2}": float((r2[rk < 10] >= GOOD_R2).mean())
        if (rk < 10).any()
        else None,
        f"ceiling_rankme_ge_{CEILING}": {
            "n": int(len(ceiling)),
            "r2_min": float(ceiling.min()) if len(ceiling) else None,
            "r2_max": float(ceiling.max()) if len(ceiling) else None,
        },
        "pc_probe_r2_max_over_trained_checkpoints": {
            str(k): float(max(c["pc_probe_r2"][str(k)] for c in trained)) for k in PC_KS[:3]
        },
    }


def summarize(records: list[dict]) -> dict:
    """Every comparison of RankMe with the probe is made within one method, never pooled.

    Only the estimator's own properties (subsample error, constant definitions) span all
    checkpoints: they do not compare methods.
    """
    variants = [v for v in VARIANT_LABEL if any(r["variant"] == v for r in records)]
    spear = {
        key: {
            VARIANT_LABEL[v]: _spearman(_column(records, key, v), _column(records, "probe_r2", v))
            for v in variants
        }
        for key in ("rankme", *DEFINITIONS)
    }
    per_run = {
        r["run"]: _spearman(
            [c["rankme"] for c in r["checkpoints"]], [c["probe_r2"] for c in r["checkpoints"]]
        )
        for r in records
    }
    k_needed = {}
    for r in records:
        last = r["checkpoints"][-1]
        good = [int(k) for k, v in last["pc_probe_r2"].items() if v >= GOOD_R2]
        k_needed[r["run"]] = min(good) if good else None
    fixed_spread = {
        n: float(
            np.max(
                [
                    abs(np.mean(c["subsample_rankme"][str(n)]) / c["rankme"] - 1)
                    for r in records
                    for c in r["checkpoints"]
                ]
            )
        )
        for n in FIXED_SIZES[:-1]
    }
    return {
        "spearman_vs_probe_r2": spear,
        "spearman_rankme_per_run": per_run,
        "by_method": {VARIANT_LABEL[v]: _method_summary(records, v) for v in variants},
        f"pc_k_needed_for_r2_ge_{GOOD_R2}_at_last_step": k_needed,
        "fixed_set_subsample_max_rel_error": fixed_spread,
        "constant_definitions": {
            key: float(_column(records, key)[0])
            for key in DEFINITIONS
            if np.ptp(_column(records, key)) == 0
        },
    }


def _fmt(rho: dict, digits: int = 2) -> str:
    return ", ".join(
        f"{k} {'constant' if v is None else format(v, f'+.{digits}f')}" for k, v in rho.items()
    )


def _save(fig, path: Path) -> None:
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    fig.tight_layout()
    fig.savefig(tmp, dpi=100)
    plt.close(fig)
    tmp.rename(path)


def _run_style(r: dict) -> dict:
    return {
        "color": f"C{list(VARIANT_LABEL).index(r['variant'])}",
        "marker": "o" if r["map"] == "pillar" else "s",
        "alpha": 1.0 if r["seed"] == 0 else 0.55,
    }


def plot_scatter(records: list[dict], summary: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    ax = axes[0]
    for r in records:
        st = _run_style(r)
        xs = [c["rankme"] for c in r["checkpoints"]]
        ys = [c["probe_r2"] for c in r["checkpoints"]]
        ax.plot(xs, ys, "-", color=st["color"], alpha=0.3 * st["alpha"], lw=0.8)
        ax.scatter(
            xs,
            ys,
            s=18,
            label=f"{r['map']} {VARIANT_LABEL[r['variant']]} s{r['seed']}",
            color=st["color"],
            marker=st["marker"],
            alpha=st["alpha"],
        )
    for i, v in enumerate(VARIANT_LABEL):  # one envelope per method, never pooled
        if any(r["variant"] == v for r in records):
            env_x, env_y = necessity_envelope(
                _column(records, "rankme", v), _column(records, "probe_r2", v)
            )
            ax.step(
                env_x,
                env_y,
                where="post",
                color=f"C{i}",
                lw=1.5,
                label=f"{VARIANT_LABEL[v]}: best R² at or below rank",
            )
    rho = summary["spearman_vs_probe_r2"]["rankme"]
    ax.set_title(
        "by run (o pillar, s U; pale: seed 1); Spearman within each method: " + _fmt(rho),
        fontsize=9,
    )
    ax.legend(fontsize=6, ncol=2, loc="lower left")
    ax = axes[1]
    xs, ys, steps = [], [], []
    for r in records:
        for c in r["checkpoints"]:
            xs.append(c["rankme"])
            ys.append(c["probe_r2"])
            steps.append(max(c["step"], 0.5))
    sc = ax.scatter(xs, ys, c=np.log10(steps), cmap="viridis", s=18)
    fig.colorbar(sc, ax=ax, label="log10 step (step 0 at 0.5)")
    ax.set_title("by training step", fontsize=9)
    for ax in axes:
        ax.set_xlabel(f"RankMe (centered encoder outputs, eps {RANKME_EPS:g})")
        ax.axhline(GOOD_R2, color="0.6", ls=":", lw=0.8)
    axes[0].set_ylabel("position probe R² (held-out half)")
    _save(fig, path)


def plot_definitions(records: list[dict], summary: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True)
    for ax, key in zip(axes.flat, DEFINITIONS, strict=True):
        for r in records:
            st = _run_style(r)
            ax.scatter(
                [c[key] for c in r["checkpoints"]],
                [c["probe_r2"] for c in r["checkpoints"]],
                s=12,
                color=st["color"],
                marker=st["marker"],
                alpha=st["alpha"],
            )
        rho = summary["spearman_vs_probe_r2"][key]
        ax.set_title(f"{key}\nSpearman " + _fmt(rho), fontsize=9)
        ax.set_xlabel(key)
    for ax in axes[:, 0]:
        ax.set_ylabel("position probe R²")
    handles = [
        plt.Line2D([], [], color=f"C{i}", marker="o", ls="", label=lab)
        for i, lab in enumerate(VARIANT_LABEL.values())
    ]
    axes[0, 0].legend(handles=handles, fontsize=8)
    _save(fig, path)


def plot_sample_size(study: list[dict], records: list[dict], path: Path) -> None:
    by_run = {r["run"]: r for r in records}
    fig, ax = plt.subplots(figsize=(8, 5))
    for s in study:
        r = by_run[s["run"]]
        sizes = sorted(int(n) for n in s["rankme"])
        full = s["rankme"][str(s["pool"])][0]
        mean = [np.mean(s["rankme"][str(n)]) / full for n in sizes]
        std = [np.std(s["rankme"][str(n)]) / full for n in sizes]
        ls = ["-", "--", ":", "-."][sorted({x["step"] for x in study}).index(s["step"]) % 4]
        ax.errorbar(
            sizes,
            mean,
            yerr=std,
            ls=ls,
            marker=_run_style(r)["marker"],
            ms=4,
            color=_run_style(r)["color"],
            capsize=2,
            label=f"{s['run']} step {s['step']} (full {full:.1f})",
        )
    ax.set_xscale("log")
    ax.axhline(1, color="k", lw=0.6)
    ax.axhline(0.95, color="0.6", lw=0.6, ls=":")
    ax.set_xlabel("number of samples")
    ax.set_ylabel("RankMe / RankMe of the full pool")
    ax.legend(fontsize=6, ncol=2)
    _save(fig, path)


def plot_pc_probe(records: list[dict], path: Path) -> None:
    variants = [v for v in VARIANT_LABEL if any(r["variant"] == v for r in records)]
    fig, axes = plt.subplots(1, len(variants), figsize=(5 * len(variants), 4.5), sharey=True)
    for ax, v in zip(np.atleast_1d(axes), variants, strict=True):
        for r in (r for r in records if r["variant"] == v):
            st = _run_style(r)
            for c, ls in ((r["checkpoints"][-1], "-"), (_lowest_rank(r), "--")):
                ks = [int(k) for k in c["pc_probe_r2"]]
                ax.plot(
                    ks,
                    list(c["pc_probe_r2"].values()),
                    ls,
                    color=st["color"],
                    marker=st["marker"],
                    ms=3,
                    alpha=st["alpha"],
                    label=f"{r['map']} s{r['seed']} step {c['step']} RankMe {c['rankme']:.1f}",
                )
        ax.set_xscale("log", base=2)
        ax.set_ylim(-0.05, 1.02)
        ax.axhline(GOOD_R2, color="0.6", ls=":", lw=0.8)
        ax.set_title(f"{VARIANT_LABEL[v]}: last step (solid), lowest RankMe (dashed)", fontsize=9)
        ax.set_xlabel("top-k principal axes given to the probe")
        ax.legend(fontsize=6)
    np.atleast_1d(axes)[0].set_ylabel("position probe R²")
    _save(fig, path)


def _lowest_rank(r: dict) -> dict:
    return min(r["checkpoints"], key=lambda c: c["rankme"])


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.rename(path)


def print_summary(summary: dict) -> None:
    print("Spearman(rank, probe R²), per definition and variant:")
    for key, rho in summary["spearman_vs_probe_r2"].items():
        print(f"  {key:20s} " + _fmt(rho, 3))
    print("Spearman(RankMe, probe R²) per run:")
    for run, rho in summary["spearman_rankme_per_run"].items():
        print(f"  {run:22s} {_fmt({'': rho}, 3)}")
    for method, val in summary["by_method"].items():
        print(f"{method}: {val}")
    for key, val in summary.items():
        if key not in ("spearman_vs_probe_r2", "spearman_rankme_per_run", "by_method"):
            print(f"{key}: {val}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", nargs="*", default=None, help="run names (default: all)")
    parser.add_argument(
        "--sample-runs",
        nargs="*",
        default=None,
        help="runs of the sample-size study (default: the seed-0 pillar runs)",
    )
    parser.add_argument("--sample-steps", nargs="*", type=int, default=[0, 37, 3000])
    parser.add_argument("--pool", type=int, default=5000, help="frames embedded afresh")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--figures", type=Path, default=None, help="default: $DATA/figures/4.6")
    args = parser.parse_args()

    runs_root = data_dir() / "runs"
    names = args.runs or sorted(p.name for p in runs_root.iterdir() if not p.name.startswith("."))
    figures = args.figures or data_dir() / "figures" / "4.6"
    figures.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    records = [measure_run(runs_root / n) for n in names]
    print(
        f"measured {sum(len(r['checkpoints']) for r in records)} checkpoints "
        f"in {time.perf_counter() - start:.0f} s"
    )
    sample_runs = args.sample_runs
    if sample_runs is None:
        # the estimator's stability, not the runs, is studied: one map, one seed, every variant
        sample_runs = [r["run"] for r in records if r["seed"] == 0 and r["map"] == "pillar"]
    study = []
    for n in sample_runs:
        study += sample_size_study(runs_root / n, args.sample_steps, args.pool, args.repeats)
        print(f"sample-size study {n}: {time.perf_counter() - start:.0f} s")
    for s in study:  # the fresh pool against the fixed set, same checkpoint
        fixed = next(
            c
            for r in records
            if r["run"] == s["run"]
            for c in r["checkpoints"]
            if c["step"] == s["step"]
        )
        s["fixed_set_rankme"] = fixed["rankme"]

    summary = summarize(records)
    full = [s["rankme"][str(s["pool"])][0] for s in study]
    summary["pool_vs_fixed_set_max_rel_diff"] = (
        float(max(abs(f / s["fixed_set_rankme"] - 1) for f, s in zip(full, study, strict=True)))
        if study
        else None
    )
    write_json(
        figures / "rankme.json",
        {
            "params": {
                "eps": RANKME_EPS,
                "centered": True,
                "pc_ks": list(PC_KS),
                "fixed_sizes": list(FIXED_SIZES),
                "pool": args.pool,
                "repeats": args.repeats,
                "sample_steps": args.sample_steps,
            },
            "summary": summary,
            "runs": records,
            "sample_size": study,
        },
    )
    plot_scatter(records, summary, figures / "scatter.png")
    plot_definitions(records, summary, figures / "definitions.png")
    if study:
        plot_sample_size(study, records, figures / "sample_size.png")
    plot_pc_probe(records, figures / "pc_probe.png")
    print_summary(summary)
    print(f"figures and rankme.json in {figures} ({time.perf_counter() - start:.0f} s)")


if __name__ == "__main__":
    main()
