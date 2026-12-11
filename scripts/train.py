"""Train the JEPA variants on each map and seed, saving log-spaced checkpoints.

    uv run python scripts/train.py [--maps pillar u] [--variants vicreg none-nosg none]
        [--seeds 0 1] [--steps 3000] [--device auto]
        [--reg-kwargs '{"weight": 10}'] [--name-suffix=-w10] [--figures DIR]

A variant is a registered regularizer name (``jepa_maze_topology.losses``), optionally
suffixed by ``-nosg`` to let the gradient flow into the targets (no stop gradient); SVReg
(Ren et al.) is ``svreg-nosg``, its per-axis floor ``svreg_axis-nosg``. ``--reg-kwargs`` (JSON)
goes to the regularizer of every variant; ``--name-suffix`` then tells the runs apart
(``<map>-<variant><suffix>-s<seed>``). Each run
writes ``$JEPA_MAZE_TOPOLOGY_DATA/runs/<map>-<variant>-s<seed>/`` (format in
``jepa_maze_topology.train``); the script then writes ``summary.json`` and
``training.png`` (std, linear-probe R^2 and effective rank against the step, log scale) in
``$JEPA_MAZE_TOPOLOGY_DATA/figures/4.3/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from jepa_maze_topology import data_dir  # noqa: E402
from jepa_maze_topology.train import TrainConfig, TrainResult, train  # noqa: E402

NOSG = "-nosg"


def config_for(map_name: str, variant: str, seed: int, args: argparse.Namespace) -> TrainConfig:
    regularizer = variant.removesuffix(NOSG)
    name = f"{map_name}-{variant}{args.name_suffix}-s{seed}" if args.name_suffix else None
    return TrainConfig(
        map=map_name,
        regularizer=regularizer,
        regularizer_kwargs=json.loads(args.reg_kwargs),
        run_name=name,
        seed=seed,
        steps=args.steps,
        stop_grad=not variant.endswith(NOSG),
        n_checkpoints=args.n_checkpoints,
        device=args.device,
    )


def series_name(config: dict) -> str:
    """The run name without its map and seed: the variant, plus the name suffix if any."""
    cfg = TrainConfig(**config)
    return cfg.name().removeprefix(f"{cfg.map}-").removesuffix(f"-s{cfg.seed}")


def plot(results: list[TrainResult], path: Path) -> None:
    maps = sorted({r.config["map"] for r in results})
    variants = sorted({series_name(r.config) for r in results})
    colors = {v: f"C{i}" for i, v in enumerate(variants)}
    metrics = [("std", "mean std per dim", "log"), ("probe_r2", "position probe R^2", "linear")]
    metrics.append(("eff_rank", "effective rank (RankMe)", "linear"))
    fig, axes = plt.subplots(len(maps), 3, figsize=(15, 3.8 * len(maps)), squeeze=False)
    for row, map_name in zip(axes, maps, strict=True):
        for ax, (key, label, yscale) in zip(row, metrics, strict=True):
            for r in results:
                if r.config["map"] != map_name:
                    continue
                v = series_name(r.config)
                steps = [max(c["step"], 0.5) for c in r.checkpoints]  # step 0 drawn at 0.5
                ax.plot(
                    steps,
                    [c[key] for c in r.checkpoints],
                    color=colors[v],
                    lw=1.2,
                    label=f"{v} s{r.config['seed']}",
                )
            ax.set(
                xscale="log",
                yscale=yscale,
                xlabel="optimizer step (0 at 0.5)",
                ylabel=label,
                title=f"{map_name}: {label}",
            )
            if key == "probe_r2":
                ax.set_ylim(-0.1, 1.02)
        row[0].legend(fontsize=7)
    fig.tight_layout()
    tmp = path.with_name(f".{path.name}.tmp.png")
    fig.savefig(tmp, dpi=110)
    plt.close(fig)
    tmp.rename(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--maps", nargs="+", default=["pillar", "u"])
    parser.add_argument("--variants", nargs="+", default=["vicreg", "none-nosg", "none"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--n-checkpoints", type=int, default=30)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reg-kwargs", default="{}", help="JSON, e.g. '{\"weight\": 10}'")
    parser.add_argument("--name-suffix", default="", help="appended to the variant in run names")
    parser.add_argument("--figures", type=Path, default=None, help="default: $DATA/figures/4.3")
    args = parser.parse_args()
    figures = args.figures or data_dir() / "figures" / "4.3"
    figures.mkdir(parents=True, exist_ok=True)

    results = []
    for map_name in args.maps:
        for variant in args.variants:
            for seed in args.seeds:
                cfg = config_for(map_name, variant, seed, args)
                r = train(cfg)
                f = r.final
                print(
                    f"{cfg.name()}: {r.seconds:.0f}s on {r.device}, step {f['step']}, "
                    f"std {f['std']:.3g}, probe R2 {f['probe_r2']:.3f}, "
                    f"eff rank {f['eff_rank']:.1f}, pred {f['pred']:.3g} -> {r.run_dir}",
                    flush=True,
                )
                results.append(r)

    summary = [
        {
            "name": TrainConfig(**r.config).name(),
            "regularizer_kwargs": r.config["regularizer_kwargs"],
            "run_dir": r.run_dir,
            "device": r.device,
            "seconds": round(r.seconds, 1),
            "final": r.final,
        }
        for r in results
    ]
    tmp = figures / ".summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    tmp.rename(figures / "summary.json")
    plot(results, figures / "training.png")
    print(f"total {sum(r.seconds for r in results):.0f}s; figure and summary in {figures}")


if __name__ == "__main__":
    main()
