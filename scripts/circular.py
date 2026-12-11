"""Is the H1 loop real? Gardner et al.'s shuffle test and circular coordinates along training.

    uv run python scripts/circular.py [--runs pillar-none-s1 ...] [--steps 13 22 ... 3000]
        [--shuffles 20] [--ks 10] [--workers 2]

For each run of ``$JEPA_MAZE_TOPOLOGY_DATA/runs/`` (all by default) and each chosen
checkpoint, the encoder (``step_<s>.pt``, on CPU) embeds every frame of the held-out
trajectories, in time order. On that cloud:

- the Gardner pipeline (:mod:`jepa_maze_topology.circular`): longest H1 bar against the
  longest of ``--shuffles`` shuffles (every latent dimension rolled independently in time);
- the kNN pipeline of 4.4 (:mod:`jepa_maze_topology.analysis`) on a fixed subset of
  ``--knn-points`` points, for every k: longest H1 bar and longest / second ratio, against
  the same shuffles;
- the circular coordinate of the longest Gardner bar, on the sampled points and extended to
  every point, aligned with the true angle around the map center.

The same tests on the true positions (x and y rolled independently) give the reference of
each map. Results go to ``$JEPA_MAZE_TOPOLOGY_DATA/circular/<run>.json`` and
``truth-<map>.json``; figures to ``$JEPA_MAZE_TOPOLOGY_DATA/figures/4.7/``:

- ``significance.png``  longest bar / shuffle threshold against the step, both pipelines
- ``decoded_final.png`` decoded coordinate against the true angle, last checkpoint
- ``concordance.png``   concordance of decoded and true angle against the step
- ``learned_null.png``  the U map as a learned null: pillar against U values, seeds x steps
- ``summary.json``      per run: first significant step, sustained, final alignment; and
  ``learned_null`` (pillar values above the largest U value, per variant and statistic)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from jepa_maze_topology import data_dir  # noqa: E402
from jepa_maze_topology.analysis import (  # noqa: E402
    N_LANDMARKS,
    h1_summary,
    knn_geodesic,
    normalize_cloud,
    persistence,
)
from jepa_maze_topology.circular import (  # noqa: E402
    align,
    circular_coordinate,
    extend_coordinate,
    gardner_barcode,
    null_test,
    roll_shuffle,
    zscore,
)
from jepa_maze_topology.data import load_dataset  # noqa: E402
from jepa_maze_topology.model import JEPA  # noqa: E402
from jepa_maze_topology.train import embed, load_run, split_trajectories  # noqa: E402

FORMAT_VERSION = 1
# 6 of the 31 log-spaced checkpoints: the escape from collapse (13, 22), the onsets of 4.4
# (22, 62, 1790), the middle and the end. Runs of FINAL_ONLY variants: the last one only.
STEPS = (13, 22, 62, 175, 1790, 3000)
FINAL_ONLY = ("none-nosg",)
VARIANT_LABEL = {"vicreg": "vicreg", "none": "sg", "none-nosg": "collapsed"}


def held_out(run) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frames, positions and angles of every state of the run's held-out trajectories."""
    cfg = run.meta["config"]
    ds = load_dataset(Path(run.meta["dataset_path"]))
    _, val = split_trajectories(ds.frames.shape[0], cfg["val_fraction"])
    frames = np.asarray(ds.frames[val]).reshape(-1, *ds.frames.shape[2:])
    positions = np.asarray(ds.positions[val], dtype=np.float64).reshape(-1, 2)
    angles = np.asarray(ds.angles[val], dtype=np.float64).ravel()
    return frames, positions, angles


def encode(run, step: int, frames: np.ndarray) -> np.ndarray:
    """Online-encoder latents of ``frames`` with the weights saved at ``step``."""
    cfg = run.meta["config"]
    model = JEPA(
        latent_dim=cfg["latent_dim"],
        image_size=frames.shape[-1],
        encoder_width=cfg["encoder_width"],
        predictor_hidden=cfg["predictor_hidden"],
        predictor_alpha=cfg["predictor_alpha"],
        predictor_residual=cfg["predictor_residual"],
        ema_momentum=cfg["ema_momentum"],
    )
    state = torch.load(run.path / f"step_{step:06d}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return embed(model, torch.from_numpy(frames)).astype(np.float64)


def knn_stats(x: np.ndarray, subset: np.ndarray, ks: tuple[int, ...], n_landmarks: int) -> dict:
    """The 4.4 pipeline on ``x[subset]``: longest H1 bar and ratio for every k."""
    xs = normalize_cloud(x[subset])
    out = {}
    for k in ks:
        s = h1_summary(persistence(knn_geodesic(xs, k), n_landmarks))
        ratio = s["h1_ratio"]
        out[str(k)] = {"longest": s["h1_longest"], "ratio": 0.0 if ratio is None else ratio}
    return out


def longest_truncated(g: dict) -> bool:
    dgm = g["ripser"]["dgms"][1]
    if len(dgm) == 0:
        return False
    return bool(dgm[int(np.argmax(dgm[:, 1] - dgm[:, 0])), 1] >= g["thresh"])


def gardner_stats(g: dict) -> dict:
    """Longest H1 bar of a Gardner barcode, and its ratio to the second (0 without a bar)."""
    h1 = g["h1"]
    ratio = 0.0 if len(h1) == 0 else (h1[0] / h1[1] if len(h1) > 1 and h1[1] > 0 else np.inf)
    return {"longest": g["longest"], "ratio": float(ratio)}


def cloud_test(x: np.ndarray, angles: np.ndarray, args, seed: int) -> dict:
    """Shuffle tests of both pipelines and the circular coordinate of one time-ordered cloud."""
    rng = np.random.default_rng(seed)
    subset = np.sort(rng.choice(len(x), min(args.knn_points, len(x)), replace=False))
    ks = tuple(args.ks)
    params = (args.n_sample, args.k_density, args.k_distance, args.metric, args.n_pca)
    g = gardner_barcode(x, *params, cocycles=True)
    real_knn = knn_stats(x, subset, ks, args.n_landmarks)
    null_g, null_knn = [], []
    for _ in range(args.shuffles):
        y = roll_shuffle(x, rng)
        null_g.append(gardner_stats(gardner_barcode(y, *params)))
        null_knn.append(knn_stats(y, subset, ks, args.n_landmarks))
    knn = {
        k: {
            stat: null_test(real_knn[k][stat], [n[k][stat] for n in null_knn])
            for stat in ("longest", "ratio")
        }
        for k in map(str, ks)
    }
    real_g = gardner_stats(g)
    out = {
        "gardner": {
            **null_test(real_g["longest"], [n["longest"] for n in null_g]),
            "h1_top": g["h1"][:5].tolist(),
            # the longest bar still alive where the filtration stops (its length is truncated)
            "truncated": longest_truncated(g),
        },
        "gardner_ratio": null_test(real_g["ratio"], [n["ratio"] for n in null_g]),
        "knn": knn,
        "null_gardner": null_g,
    }
    dgm = g["ripser"]["dgms"][1]
    if len(dgm):
        i = int(np.argmax(dgm[:, 1] - dgm[:, 0]))
        theta, verts = circular_coordinate(g["dist"], *dgm[i], g["ripser"]["cocycles"][1][i])
        idx = g["sample"][verts]
        z = zscore(x)
        full = extend_coordinate(z, z[idx], theta)
        out["decoded"] = {
            "sampled": align(theta, angles[idx], args.n_perm, rng),
            "all": align(full, angles, args.n_perm, rng),
            # a thinned copy for the figures: (decoded, true) on every 4th point
            "points": np.stack([full[::4], angles[::4]]).round(4).tolist(),
        }
    return out


def steps_of(run, args) -> list[int]:
    """The chosen steps the run has; only its last one for a ``--final-only`` variant."""
    cfg = run.meta["config"]
    if cfg["regularizer"] + ("" if cfg["stop_grad"] else "-nosg") in args.final_only:
        return [run.steps[-1]]
    return [s for s in args.steps if s in run.steps]


def _job(job: tuple) -> dict:
    run_dir, step, args = job
    torch.set_num_threads(1)
    start = time.perf_counter()
    run = load_run(Path(run_dir))
    frames, _, angles = held_out(run)
    x = encode(run, step, frames)
    rec = {"step": step, "std": float(x.std(axis=0).mean())}
    rec.update(cloud_test(x, angles, args, seed=step))
    rec["seconds"] = time.perf_counter() - start
    print(f"{Path(run_dir).name} step {step}: {rec['seconds']:.0f} s", flush=True)
    return rec


def _truth_job(job: tuple) -> dict:
    run_dir, args = job
    run = load_run(Path(run_dir))
    _, positions, angles = held_out(run)
    # Gardner's pipeline on the true 2-D positions: no projection below 2 dimensions.
    targs = argparse.Namespace(**{**vars(args), "n_pca": None})
    return {"map": run.meta["config"]["map"], **cloud_test(positions, angles, targs, seed=0)}


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.rename(path)


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    tmp = path.with_name(f".{path.name}.tmp.png")
    fig.savefig(tmp, dpi=100)
    plt.close(fig)
    tmp.rename(path)


def _style(rec: dict) -> dict:
    variants = list(VARIANT_LABEL)
    return {
        "color": f"C{variants.index(rec['variant'])}",
        "ls": "-" if rec["seed"] == 0 else "--",
        "marker": "o",
        "ms": 3,
        "label": f"{VARIANT_LABEL[rec['variant']]} s{rec['seed']}",
    }


def first_and_sustained(steps: list[int], ok: list[bool]) -> tuple[int | None, int | None]:
    """First significant step, and first one that stays significant to the last checkpoint."""
    first = next((s for s, o in zip(steps, ok, strict=True) if o), None)
    sustained = next((s for i, s in enumerate(steps) if all(ok[i:])), None)
    return first, sustained


def summarize(records: list[dict], ks: tuple[int, ...]) -> dict:
    out = {}
    for r in records:
        steps = [c["step"] for c in r["checkpoints"]]
        row = {"map": r["map"], "variant": r["variant"], "seed": r["seed"]}
        for name, get in [
            ("gardner", lambda c: c["gardner"]),
            ("gardner_ratio", lambda c: c["gardner_ratio"]),
        ] + [
            (f"knn_k{k}_{stat}", lambda c, k=k, stat=stat: c["knn"][str(k)][stat])
            for k in ks
            for stat in ("longest", "ratio")
        ]:
            ok = [get(c)["significant"] for c in r["checkpoints"]]
            ok95 = [get(c)["significant_p95"] for c in r["checkpoints"]]
            first, sus = first_and_sustained(steps, ok)
            row[name] = {
                "first": first,
                "sustained": sus,
                "first_p95": first_and_sustained(steps, ok95)[0],
                "n_significant": int(sum(ok)),
            }
        last = r["checkpoints"][-1]
        if "decoded" in last:
            row["final_decoded"] = {
                part: {
                    key: last["decoded"][part][key]
                    for key in ("concordance", "corr", "mae_deg", "p_value")
                }
                for part in ("sampled", "all")
            }
        out[r["run"]] = row
    return out


def plot_significance(records, truths, ks, path: Path) -> None:
    maps = sorted({r["map"] for r in records})
    panels = [("gardner", None)] + [(f"knn k={k}", k) for k in ks]
    fig, axes = plt.subplots(len(panels), len(maps), figsize=(6 * len(maps), 2.8 * len(panels)))
    axes = np.atleast_2d(axes).reshape(len(panels), len(maps))
    for col, m in enumerate(maps):
        for row, (label, k) in enumerate(panels):
            ax = axes[row, col]
            for r in (r for r in records if r["map"] == m):
                xs = [max(c["step"], 0.5) for c in r["checkpoints"]]
                tests = [
                    c["gardner"] if k is None else c["knn"][str(k)]["longest"]
                    for c in r["checkpoints"]
                ]
                ys = [t["real"] / t["threshold"] if t["threshold"] > 0 else np.nan for t in tests]
                ax.plot(xs, ys, **_style(r))
            t = truths[m]["gardner"] if k is None else truths[m]["knn"][str(k)]["longest"]
            if t["threshold"] > 0:
                ax.axhline(
                    t["real"] / t["threshold"], color="0.5", ls="-.", lw=0.8, label="true positions"
                )
            ax.axhline(1.0, color="k", lw=0.6, ls=":")
            ax.set(xscale="log", title=f"{m}: {label}, longest H1 / max over shuffles")
        axes[0, col].legend(fontsize=7)
        axes[-1, col].set_xlabel("optimizer step (0 at 0.5)")
    _save(fig, path)


def plot_decoded(records, path: Path) -> None:
    n = len(records)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), squeeze=False)
    for ax, r in zip(axes.ravel(), records, strict=False):
        last = r["checkpoints"][-1]
        ax.set_title(f"{r['run']} @ {last['step']}", fontsize=8)
        if "decoded" not in last:
            ax.text(0.5, 0.5, "no H1 bar", ha="center", transform=ax.transAxes)
            continue
        a = last["decoded"]["all"]
        dec, true = np.array(last["decoded"]["points"])
        aligned = np.mod(a["sign"] * dec + a["rotation"] + np.pi, 2 * np.pi) - np.pi
        ax.scatter(true, aligned, s=2, alpha=0.4)
        ax.set(xlabel="true angle", ylabel="decoded (aligned)")
        ax.text(
            0.02,
            0.98,
            f"R={a['concordance']:.2f}\nsig={last['gardner']['significant']}",
            va="top",
            fontsize=7,
            transform=ax.transAxes,
        )
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    _save(fig, path)


def plot_concordance(records, truths, path: Path) -> None:
    maps = sorted({r["map"] for r in records})
    fig, axes = plt.subplots(1, len(maps), figsize=(6 * len(maps), 3.5), squeeze=False)
    for ax, m in zip(axes[0], maps, strict=True):
        for r in (r for r in records if r["map"] == m):
            cps = [c for c in r["checkpoints"] if "decoded" in c]
            xs = [max(c["step"], 0.5) for c in cps]
            ax.plot(xs, [c["decoded"]["all"]["concordance"] for c in cps], **_style(r))
            sig = [c for c in cps if c["gardner"]["significant"]]
            ax.scatter(
                [max(c["step"], 0.5) for c in sig],
                [c["decoded"]["all"]["concordance"] for c in sig],
                s=40,
                facecolors="none",
                edgecolors="k",
            )
        if "decoded" in truths[m]:
            ax.axhline(
                truths[m]["decoded"]["all"]["concordance"],
                color="0.5",
                ls="-.",
                label="true positions",
            )
        ax.set(
            xscale="log",
            ylim=(0, 1),
            xlabel="optimizer step (0 at 0.5)",
            title=f"{m}: concordance decoded / true angle (circled: significant bar)",
        )
        ax.legend(fontsize=7)
    _save(fig, path)


def compute(runs_root: Path, names: list[str], args, out: Path):
    """Run every test, write ``<run>.json`` and ``truth-<map>.json``, return them."""
    runs = {n: load_run(runs_root / n) for n in names}
    maps = {}
    for n, run in runs.items():
        maps.setdefault(run.meta["config"]["map"], n)
    jobs = [(str(runs_root / n), s, args) for n in names for s in steps_of(runs[n], args)]
    with ProcessPoolExecutor(args.workers) as pool:
        truth_list = list(pool.map(_truth_job, [(str(runs_root / n), args) for n in maps.values()]))
        done = list(pool.map(_job, jobs))
    truths = {t["map"]: t for t in truth_list}
    for m, t in truths.items():
        write_json(out / f"truth-{m}.json", t)

    params = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    records = []
    for n, run in runs.items():
        cfg = run.meta["config"]
        cps = sorted(
            (r for j, r in zip(jobs, done, strict=True) if Path(j[0]).name == n),
            key=lambda r: r["step"],
        )
        rec = {
            "format_version": FORMAT_VERSION,
            "run": n,
            "map": cfg["map"],
            "variant": cfg["regularizer"] + ("" if cfg["stop_grad"] else "-nosg"),
            "seed": cfg["seed"],
            "params": params,
            "checkpoints": cps,
        }
        write_json(out / f"{n}.json", rec)
        records.append(rec)
    return records, truths


LEARNED_STATS = (
    ("gardner ratio", lambda c, k: c["gardner_ratio"]["real"]),
    ("gardner longest", lambda c, k: c["gardner"]["real"]),
    ("knn ratio", lambda c, k: c["knn"][str(k)]["ratio"]["real"]),
    ("knn longest", lambda c, k: c["knn"][str(k)]["longest"]["real"]),
)


def learned_null(records: list[dict], k: int) -> dict:
    """The U map, trained the same way, as a learned null for the pillar.

    Per variant and statistic: every pillar value and every U value (seeds x steps), the
    largest U value, and the share of pillar values above it.
    """
    out = {}
    for variant in sorted({r["variant"] for r in records}):
        row = {}
        for name, get in LEARNED_STATS:
            vals = {
                m: [
                    get(c, k)
                    for r in records
                    if r["map"] == m and r["variant"] == variant
                    for c in r["checkpoints"]
                ]
                for m in ("pillar", "u")
            }
            u_max = max(vals["u"]) if vals["u"] else None
            above = [v > u_max for v in vals["pillar"]] if u_max is not None else []
            row[name] = {
                "pillar": vals["pillar"],
                "u": vals["u"],
                "u_max": u_max,
                "pillar_above_u_max": float(np.mean(above)) if above else None,
            }
        out[VARIANT_LABEL[variant]] = row
    return out


def plot_learned_null(records: list[dict], truths: dict, k: int, path: Path) -> None:
    variants = [v for v in VARIANT_LABEL if any(r["variant"] == v for r in records)]
    fig, axes = plt.subplots(
        1, len(LEARNED_STATS), figsize=(4 * len(LEARNED_STATS), 3.6), squeeze=False
    )
    truth_get = {
        "gardner ratio": lambda t: t["gardner_ratio"]["real"],
        "gardner longest": lambda t: t["gardner"]["real"],
        "knn ratio": lambda t: t["knn"][str(k)]["ratio"]["real"],
        "knn longest": lambda t: t["knn"][str(k)]["longest"]["real"],
    }
    for ax, (name, get) in zip(axes[0], LEARNED_STATS, strict=True):
        for i, v in enumerate(variants):
            for j, (m, color) in enumerate((("pillar", "C0"), ("u", "C3"))):
                ys = [
                    get(c, k)
                    for r in records
                    if r["map"] == m and r["variant"] == v
                    for c in r["checkpoints"]
                ]
                xs = (
                    np.full(len(ys), 3 * i + j)
                    + np.linspace(-0.25, 0.25, max(len(ys), 1))[: len(ys)]
                )
                ax.scatter(xs, ys, s=12, color=color, label=m if i == 0 else None)
        for m, color in (("pillar", "C0"), ("u", "C3")):
            if m in truths:
                ax.axhline(truth_get[name](truths[m]), color=color, ls="-.", lw=0.8)
        ax.set_xticks([3 * i + 0.5 for i in range(len(variants))])
        ax.set_xticklabels([VARIANT_LABEL[v] for v in variants])
        ax.set_yscale("log")
        ax.set_title(f"{name}{'' if name.startswith('gardner') else f', k={k}'}", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle(
        "U map as a learned null: pillar (blue) vs U (red), seeds x steps; "
        "dash-dot: true positions",
        fontsize=9,
    )
    _save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", default=None, help="run names (default: all)")
    parser.add_argument("--steps", nargs="+", type=int, default=list(STEPS))
    parser.add_argument("--shuffles", type=int, default=20)
    parser.add_argument("--metric", default="euclidean", choices=["euclidean", "cosine"])
    parser.add_argument("--n-pca", type=int, default=6)
    parser.add_argument("--n-sample", type=int, default=500)
    parser.add_argument("--k-density", type=int, default=400)
    parser.add_argument("--k-distance", type=int, default=330)
    parser.add_argument("--ks", nargs="+", type=int, default=[10])
    parser.add_argument(
        "--final-only", nargs="*", default=list(FINAL_ONLY), help="variants: last step only"
    )
    parser.add_argument("--knn-points", type=int, default=1000)
    parser.add_argument("--n-landmarks", type=int, default=N_LANDMARKS)
    parser.add_argument("--n-perm", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=min(2, os.cpu_count() or 1))
    parser.add_argument(
        "--replot", action="store_true", help="figures and summary from the saved results only"
    )
    parser.add_argument("--figures", type=Path, default=None, help="default: $DATA/figures/4.7")
    args = parser.parse_args()

    runs_root = data_dir() / "runs"
    out = data_dir() / "circular"
    if args.runs:
        names = args.runs
    elif args.replot:  # the runs that have results, not every run directory there is now
        names = sorted(p.stem for p in out.glob("*.json") if not p.stem.startswith("truth-"))
    else:
        names = sorted(p.name for p in runs_root.iterdir() if (p / "metrics.json").exists())
    figures = args.figures or data_dir() / "figures" / "4.7"
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    ks = tuple(args.ks)

    if args.replot:
        records = [json.loads((out / f"{n}.json").read_text()) for n in names]
        truths = {
            m: json.loads((out / f"truth-{m}.json").read_text())
            for m in sorted({r["map"] for r in records})
        }
    else:
        records, truths = compute(runs_root, names, args, out)

    summary = summarize(records, ks)
    summary["truth"] = {
        m: {
            "gardner": t["gardner"],
            "knn": t["knn"],
            "decoded": {p: t["decoded"][p] for p in ("sampled", "all")} if "decoded" in t else None,
        }
        for m, t in truths.items()
    }
    summary["learned_null"] = learned_null(records, ks[0])
    write_json(figures / "summary.json", summary)
    plot_learned_null(records, truths, ks[0], figures / "learned_null.png")
    plot_significance(records, truths, ks, figures / "significance.png")
    plot_decoded(records, figures / "decoded_final.png")
    plot_concordance(records, truths, figures / "concordance.png")
    for n in names:
        s = summary[n]
        line = f"{n}: gardner first/sustained {s['gardner']['first']}/{s['gardner']['sustained']}"
        line += "".join(
            f"; knn k{k} longest {s[f'knn_k{k}_longest']['first']}"
            f"/{s[f'knn_k{k}_longest']['sustained']}"
            for k in ks
        )
        if "final_decoded" in s:
            line += f"; final R {s['final_decoded']['all']['concordance']:.2f}"
        print(line)
    print(f"results in {out}; figures in {figures}")


if __name__ == "__main__":
    main()
