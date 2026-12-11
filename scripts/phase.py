"""Drive vs decay phase boundary on the mazes: linear JEPA grid, convolutional alpha sweep.

    uv run python scripts/phase.py linear [--map pillar] [--alphas ...] [--keeps ...]
        [--seeds 0 1 2] [--time 100] [--jobs 3]
    uv run python scripts/phase.py conv [--map pillar] [--alphas ...] [--seeds 0 1 2]
        [--steps 600] [--device auto]
    uv run python scripts/phase.py report [--map pillar]

``linear`` trains the linear JEPA on whitened PCA frames (``jepa_maze_topology.phase``) over
a grid of predictor scale ``alpha`` x context pixel keep probability, on CPU; ``conv`` sweeps
``alpha`` on the convolutional JEPA of ``jepa_maze_topology.train`` (no regularizer, stop
gradient), with the drive / decay ratios estimated at initialization. Each writes
``$JEPA_MAZE_TOPOLOGY_DATA/phase/<map>/{linear,conv}.json``. ``report`` reads them and
writes, in ``$JEPA_MAZE_TOPOLOGY_DATA/figures/4.5/``: ``mu_alpha.png`` (mu50 against
alpha), ``phase_<map>.png`` (phase diagram with the mu = 1 boundary), ``rank_<map>.png``
(effective rank against r_tight, grown directions against r_tight), ``conv_<map>.png`` and
``summary_<map>.json``.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# One BLAS thread per process: the matrices are 32 x 32, and the grid runs in parallel.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from jepa_maze_topology import data_dir  # noqa: E402
from jepa_maze_topology import phase as ph  # noqa: E402
from jepa_maze_topology.data import load_dataset  # noqa: E402
from jepa_maze_topology.model import JEPA  # noqa: E402
from jepa_maze_topology.train import TrainConfig, split_trajectories, train  # noqa: E402

ALPHAS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
KEEPS = [1.0, 0.7, 0.5, 0.3, 0.15, 0.05]
CONV_ALPHAS = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]


def out_dir(map_name: str) -> Path:
    path = data_dir() / "phase" / map_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def figures_dir() -> Path:
    path = data_dir() / "figures" / "4.5"
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.rename(path)


def save_fig(fig, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp.png")
    fig.savefig(tmp, dpi=110)
    plt.close(fig)
    tmp.rename(path)


# ---------------------------------------------------------------- linear grid

_DATA: ph.LinearData | None = None


def _worker_init(data: ph.LinearData) -> None:
    global _DATA
    _DATA = data


def _run_linear(cfg: ph.LinearConfig) -> dict:
    assert _DATA is not None
    return ph.train_linear(_DATA, cfg)


def run_linear(args: argparse.Namespace) -> None:
    ds = load_dataset(data_dir() / "mazes" / args.map)
    data = ph.prepare_linear_data(ds, n_components=args.components)
    configs = [
        ph.LinearConfig(alpha=a, keep=k, seed=s, time=args.time, latent_dim=args.latent_dim)
        for a in args.alphas
        for k in args.keeps
        for s in args.seeds
    ]
    with ProcessPoolExecutor(args.jobs, initializer=_worker_init, initargs=(data,)) as pool:
        results = []
        for r in pool.map(_run_linear, configs):
            c, th = r["config"], r["theory"]
            print(
                f"alpha {c['alpha']:g} keep {c['keep']:g} s{c['seed']}: "
                f"signed |U| {th['signed']['n_escape']} r_tight {th['signed']['r_tight']}, "
                f"exact {th['exact']['n_escape']}, escaped {ph.escaped(r)}, "
                f"erank {r['checkpoints'][-1]['eff_rank']:.2f}",
                flush=True,
            )
            results.append(r)
    path = out_dir(args.map) / "linear.json"
    write_json(path, {"map": args.map, "n_components": args.components, "runs": results})
    print(f"{len(results)} runs -> {path}")


# ---------------------------------------------------------------- convolutional sweep


def conv_pairs(map_name: str, n: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """``n`` random (frame t, frame t + 1) pairs and their actions from training trajectories."""
    ds = load_dataset(data_dir() / "mazes" / map_name)
    train_traj, _ = split_trajectories(ds.frames.shape[0], 0.2)
    rng = np.random.default_rng(seed)
    traj = rng.choice(train_traj, n)
    t = rng.integers(0, ds.frames.shape[1] - 1, n)
    frames = np.stack([ds.frames[traj, t], ds.frames[traj, t + 1]], axis=1)
    return torch.from_numpy(frames), torch.from_numpy(np.asarray(ds.actions[traj, t]))


def run_conv(args: argparse.Namespace) -> None:
    frames, actions = conv_pairs(args.map, args.pairs)
    runs = []
    for alpha in args.alphas:
        for seed in args.seeds:
            cfg = TrainConfig(
                map=args.map,
                regularizer="none",
                seed=seed,
                steps=args.steps,
                predictor_alpha=alpha,
                n_checkpoints=args.n_checkpoints,
                save=False,
                device=args.device,
            )
            torch.manual_seed(seed)  # the same initialization as train() below
            model = JEPA(predictor_alpha=alpha)
            mu = ph.conv_mu(model, frames, actions)
            r = train(cfg)
            f0, f1 = r.checkpoints[0], r.final
            print(
                f"alpha {alpha:g} s{seed}: mu50 {mu['abs']['mu50']:.3g}, signed |U| "
                f"{mu['signed']['n_escape']}; std {f0['std']:.2g} -> {f1['std']:.2g}, "
                f"R2 {f1['probe_r2']:.3f}, erank {f1['eff_rank']:.1f} ({r.seconds:.0f}s)",
                flush=True,
            )
            runs.append({"alpha": alpha, "seed": seed, "mu": mu, "checkpoints": r.checkpoints})
    path = out_dir(args.map) / "conv.json"
    write_json(path, {"map": args.map, "steps": args.steps, "runs": runs})
    print(f"{len(runs)} runs -> {path}")


# The convolutional latent starts tiny (std ~2e-4): escaping runs grow it by 100x or more,
# collapsed ones only drift (1.5x); a factor of 10 separates the two.
CONV_ESCAPE_FACTOR = 10.0


def conv_escaped(run: dict) -> bool:
    """The embedding std grew ``CONV_ESCAPE_FACTOR`` times (the latent left collapse)."""
    return run["checkpoints"][-1]["std"] > CONV_ESCAPE_FACTOR * run["checkpoints"][0]["std"]


# ---------------------------------------------------------------- report


def _grid(runs: list[dict], key, alphas, keeps) -> np.ndarray:
    out = np.full((len(keeps), len(alphas)), np.nan)
    for i, k in enumerate(keeps):
        for j, a in enumerate(alphas):
            vals = [key(r) for r in runs if r["config"]["alpha"] == a and r["config"]["keep"] == k]
            if vals:
                out[i, j] = float(np.mean(vals))
    return out


def report_linear(map_name: str, figures: Path) -> dict:
    blob = json.loads((out_dir(map_name) / "linear.json").read_text())
    runs = blob["runs"]
    summary = ph.summarize_linear(runs)
    alphas = sorted({r["config"]["alpha"] for r in runs})
    keeps = sorted({r["config"]["keep"] for r in runs})
    la = np.log10(alphas)

    panels = [
        ("share of runs escaped", lambda r: float(ph.escaped(r)), "viridis"),
        ("final effective rank", lambda r: r["checkpoints"][-1]["eff_rank"], "magma"),
        (
            "final position probe R^2 (live part)",
            lambda r: r["checkpoints"][-1]["probe_r2"],
            "cividis",
        ),
    ]
    # predicted share of escaping seeds per cell; the boundary is its 0.5 level
    signed = _grid(runs, lambda r: float(r["theory"]["signed"]["n_escape"] > 0), alphas, keeps)
    abs_form = _grid(runs, lambda r: float(r["theory"]["abs"]["n_escape"] > 0), alphas, keeps)
    exact = _grid(runs, lambda r: float(r["theory"]["exact"]["n_escape"] > 0), alphas, keeps)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (title, key, cmap) in zip(axes, panels, strict=True):
        g = _grid(runs, key, alphas, keeps)
        im = ax.pcolormesh(la, keeps, g, cmap=cmap, shading="nearest")
        fig.colorbar(im, ax=ax)
        for grid, color, style in (
            (signed, "red", "-"),
            (exact, "white", "--"),
            (abs_form, "orange", ":"),
        ):
            if np.nanmin(grid) < 0.5 < np.nanmax(grid):
                ax.contour(la, keeps, grid, levels=[0.5], colors=color, linestyles=style)
        ax.set(xlabel="log10 alpha (predictor scale)", ylabel="context pixel keep", title=title)
    fig.suptitle(
        f"{map_name}: linear JEPA, {len(runs)} runs (mean over seeds). mu = 1 boundary: red, "
        "signed form (Prop. J.5); white dashed, exact Jacobian; orange dotted, abs form "
        "(Eq. 51, drawn only if it crosses)"
    )
    fig.tight_layout()
    save_fig(fig, figures / f"phase_{map_name}.png")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    erank = [r["checkpoints"][-1]["eff_rank"] for r in runs]
    grown = [max(ph.n_grown(r)) for r in runs]
    color = [np.log10(r["config"]["alpha"]) for r in runs]
    for ax, form in zip(axes[:2], ("abs", "signed"), strict=True):
        rt = [r["theory"][form]["r_tight"] for r in runs]
        sc = ax.scatter(rt, erank, c=color, cmap="coolwarm", s=14)
        ax.set(
            xlabel=f"r_tight ({form})",
            ylabel="final effective rank",
            title=f"rho = {summary['spearman_erank'][f'r_tight_{form}']:.2f}",
        )
    fig.colorbar(sc, ax=axes[1], label="log10 alpha")
    rt = [r["theory"]["signed"]["r_tight"] for r in runs]
    axes[2].scatter(rt, grown, c=color, cmap="coolwarm", s=14)
    top = max(max(rt), max(grown)) + 1
    axes[2].plot([0, top], [0, top], "k--", lw=1)
    axes[2].set(
        xlabel="r_tight (signed)",
        ylabel="singular values of W grown past the initial top",
        title=f"bound holds in {100 * summary['bound']['signed']:.0f}% of runs",
    )
    fig.suptitle(f"{map_name}: rank budget (Cor. 3.3)")
    fig.tight_layout()
    save_fig(fig, figures / f"rank_{map_name}.png")

    full = [r for r in runs if r["config"]["keep"] == 1.0]
    summary["mu50_alpha_init"] = {
        str(a): float(
            np.median([r["theory"]["abs"]["mu50"] for r in full if r["config"]["alpha"] == a])
        )
        for a in alphas
    }
    summary["mu50_alpha_final"] = {
        str(a): float(np.median([r["final_mu"]["mu50"] for r in full if r["config"]["alpha"] == a]))
        for a in alphas
    }
    return summary


def report(args: argparse.Namespace) -> None:
    figures = figures_dir()
    summary = {"map": args.map}
    have_linear = (out_dir(args.map) / "linear.json").exists()
    have_conv = (out_dir(args.map) / "conv.json").exists()
    if have_linear:
        summary["linear"] = report_linear(args.map, figures)
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    if have_linear:
        lin = summary["linear"]
        a = np.array([float(k) for k in lin["mu50_alpha_init"]])
        for key, style, label in (
            ("mu50_alpha_init", "o-", "linear, init"),
            ("mu50_alpha_final", "s--", "linear, end of training"),
        ):
            ax.plot(a, list(lin[key].values()), style, label=label)
        lin["slope_init"] = float(
            np.polyfit(np.log10(a), np.log10(list(lin["mu50_alpha_init"].values())), 1)[0]
        )
    if have_conv:
        conv = json.loads((out_dir(args.map) / "conv.json").read_text())
        summary["conv"] = report_conv(conv, figures, args.map)
        ca = np.array(sorted({r["alpha"] for r in conv["runs"]}))
        mu50 = [
            np.median([r["mu"]["abs"]["mu50"] for r in conv["runs"] if r["alpha"] == x]) for x in ca
        ]
        ax.plot(ca, mu50, "^-", label="convolutional (MLP predictor), init")
        summary["conv"]["slope_init"] = float(np.polyfit(np.log10(ca), np.log10(mu50), 1)[0])
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set(xscale="log", yscale="log", xlabel="alpha", ylabel="mu50 (abs form, Eq. 51)")
    ax.set_title(f"{args.map}: mu50 against predictor scale (Eq. 9: slope -1)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, figures / "mu_alpha.png")
    write_json(figures / f"summary_{args.map}.json", summary)
    print(json.dumps(summary, indent=1))


def report_conv(conv: dict, figures: Path, map_name: str) -> dict:
    runs = conv["runs"]
    alphas = sorted({r["alpha"] for r in runs})
    obs = [conv_escaped(r) for r in runs]
    out = {
        "n_runs": len(runs),
        "n_escaped": int(sum(obs)),
        "accuracy": {
            form: float(
                np.mean(
                    [(r["mu"][form]["n_escape"] > 0) == o for r, o in zip(runs, obs, strict=True)]
                )
            )
            for form in ("abs", "signed")
        },
        "per_alpha": {
            str(a): {
                "escaped": float(np.mean([conv_escaped(r) for r in runs if r["alpha"] == a])),
                "mu50": float(np.median([r["mu"]["abs"]["mu50"] for r in runs if r["alpha"] == a])),
                "signed_mu_max": float(
                    np.median([r["mu"]["signed"]["mu_max"] for r in runs if r["alpha"] == a])
                ),
                "final_std": float(
                    np.mean([r["checkpoints"][-1]["std"] for r in runs if r["alpha"] == a])
                ),
                "final_probe_r2": float(
                    np.mean([r["checkpoints"][-1]["probe_r2"] for r in runs if r["alpha"] == a])
                ),
                "final_eff_rank": float(
                    np.mean([r["checkpoints"][-1]["eff_rank"] for r in runs if r["alpha"] == a])
                ),
            }
            for a in alphas
        },
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    cmap = plt.get_cmap("coolwarm")
    for r in runs:
        c = cmap((np.log10(r["alpha"]) - np.log10(alphas[0])) / np.ptp(np.log10(alphas)))
        steps = [max(k["step"], 0.5) for k in r["checkpoints"]]
        for ax, key in zip(axes, ("std", "probe_r2", "eff_rank"), strict=True):
            ax.plot(
                steps,
                [k[key] for k in r["checkpoints"]],
                color=c,
                lw=1,
                label=f"alpha {r['alpha']:g}" if r["seed"] == 0 else None,
            )
    for ax, key in zip(axes, ("std", "probe_r2", "eff_rank"), strict=True):
        ax.set(xscale="log", xlabel="step (0 at 0.5)", ylabel=key)
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"{map_name}: convolutional JEPA, no regularizer, alpha sweep")
    fig.tight_layout()
    save_fig(fig, figures / f"conv_{map_name}.png")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    lin = sub.add_parser("linear")
    lin.add_argument("--map", default="pillar")
    lin.add_argument("--alphas", nargs="+", type=float, default=ALPHAS)
    lin.add_argument("--keeps", nargs="+", type=float, default=KEEPS)
    lin.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    lin.add_argument("--time", type=float, default=100.0)
    lin.add_argument("--components", type=int, default=32)
    lin.add_argument("--latent-dim", type=int, default=32)
    lin.add_argument("--jobs", type=int, default=3)
    conv = sub.add_parser("conv")
    conv.add_argument("--map", default="pillar")
    conv.add_argument("--alphas", nargs="+", type=float, default=CONV_ALPHAS)
    conv.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    conv.add_argument("--steps", type=int, default=600)
    conv.add_argument("--n-checkpoints", type=int, default=15)
    conv.add_argument("--pairs", type=int, default=1000)
    conv.add_argument("--device", default="auto")
    rep = sub.add_parser("report")
    rep.add_argument("--map", default="pillar")
    args = parser.parse_args()
    {"linear": run_linear, "conv": run_conv, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
