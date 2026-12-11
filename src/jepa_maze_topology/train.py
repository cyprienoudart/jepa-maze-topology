"""Train the action-conditioned JEPA and save checkpoints along a log-spaced schedule.

Entry point for code: :func:`train` takes a :class:`TrainConfig` and returns a
:class:`TrainResult` (metrics at every checkpoint, wall time), so short runs can be launched
in a loop (phase diagrams, sweeps). ``scripts/train.py`` is the command line around it.

Run directory (format version 1), written when ``config.save`` is true, by default under
``$JEPA_MAZE_TOPOLOGY_DATA/runs/<map>-<variant>-s<seed>/`` (outside the repository; the
variant is the regularizer, plus ``-nosg`` without stop gradient), through a temporary
directory renamed at the end (never half a run):

- ``config.json``         the full :class:`TrainConfig`, plus ``format_version``, device,
  dataset path and ``checkpoint_steps``
- ``fixed_set.npz``       the fixed image set embedded at every checkpoint, the same for every
  run on a map (it depends only on the dataset, ``val_fraction``, ``fixed_set_size`` and
  ``fixed_set_seed``, never on the training seed): ``traj`` int64 (F,) and ``t`` int64 (F,)
  indices into the dataset, ``positions`` float32 (F, 2) in cells, ``angles`` float32 (F,),
  ``probe_fit`` bool (F,) (the half used to fit the position probe; the other half scores it).
  Images come from held-out (validation) trajectories only.
- ``step_<s>.npz``        one per checkpoint, ``<s>`` the exact optimizer step zero-padded to
  6 digits (``step_000000`` is the initialization):

  - ``step``                 int, number of optimizer updates done
  - ``embeddings``           float32 (F, D), online-encoder latents of the fixed set
  - ``singular_values``      float32 (min(F, D),), of the centered embeddings, descending
  - ``singular_values_raw``  float32 (min(F, D),), of the raw (uncentered) embeddings
  - ``std``                  float, mean over dimensions of the per-dimension std
  - ``eff_rank``             float, RankMe (:func:`~jepa_maze_topology.analysis.rankme`) of
    the centered embeddings
  - ``probe_r2``             float, R^2 of a linear probe of the position (fit / score halves)
  - ``loss``, ``pred``, ``reg``  float, training losses averaged since the previous
    checkpoint (NaN at step 0)
- ``step_<s>.pt``         model ``state_dict`` at that step (when ``save_weights``)
- ``metrics.json``        the scalars of every checkpoint, wall time, device

Read a run back with :func:`load_run`. Device: MPS when available, else CPU (``device``);
MPS kernels are not bitwise deterministic, so two runs with the same seed agree closely but
not exactly.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from jepa_maze_topology import data_dir
from jepa_maze_topology.analysis import rankme
from jepa_maze_topology.data import Dataset, load_dataset
from jepa_maze_topology.losses import get_regularizer, jepa_loss
from jepa_maze_topology.model import JEPA

RUN_FORMAT_VERSION = 1


@dataclass
class TrainConfig:
    map: str = "pillar"
    regularizer: str = "vicreg"
    regularizer_kwargs: dict = field(default_factory=dict)
    seed: int = 0
    steps: int = 3000
    batch_size: int = 64
    horizon: int = 3
    lr: float = 3e-4
    weight_decay: float = 0.0
    latent_dim: int = 32
    encoder_width: int = 32
    predictor_hidden: int = 256
    predictor_alpha: float = 1.0
    predictor_residual: bool = False
    ema_momentum: float = 0.0
    stop_grad: bool = True
    n_checkpoints: int = 30
    val_fraction: float = 0.2
    fixed_set_size: int = 1000
    fixed_set_seed: int = 0
    dataset: str | None = None  # default: $DATA/mazes/<map>
    out_dir: str | None = None  # default: $DATA/runs/<run_name>
    run_name: str | None = None  # default: <map>-<variant>-s<seed>
    save: bool = True
    save_weights: bool = True
    device: str = "auto"

    def variant(self) -> str:
        """Regularizer name, with ``-nosg`` when the gradient also flows into the targets."""
        return self.regularizer + ("" if self.stop_grad else "-nosg")

    def name(self) -> str:
        return self.run_name or f"{self.map}-{self.variant()}-s{self.seed}"


@dataclass
class TrainResult:
    config: dict
    run_dir: str | None
    device: str
    seconds: float
    checkpoints: list[dict]

    @property
    def final(self) -> dict:
        return self.checkpoints[-1]


def checkpoint_steps(total: int, n: int) -> list[int]:
    """Step 0 plus about ``n`` distinct steps spread on a log scale from 1 to ``total``."""
    if total <= n:
        return list(range(total + 1))
    k = n
    while True:
        steps = np.unique(np.round(np.geomspace(1, total, k)).astype(int))
        if len(steps) >= n:
            return [0, *steps.tolist()]
        k += 1


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def split_trajectories(n_traj: int, val_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """Train and validation trajectory indices: the last ``val_fraction`` are held out."""
    n_val = max(2, int(round(n_traj * val_fraction)))
    if n_val >= n_traj:
        raise ValueError(f"{n_traj} trajectories leave none for training")
    return np.arange(n_traj - n_val), np.arange(n_traj - n_val, n_traj)


def fixed_set(ds: Dataset, val_traj: np.ndarray, size: int, seed: int) -> dict[str, np.ndarray]:
    """Frames drawn once from held-out trajectories, sorted by (trajectory, step)."""
    n_states = ds.frames.shape[1]
    flat = np.random.default_rng(seed).choice(
        len(val_traj) * n_states, size=min(size, len(val_traj) * n_states), replace=False
    )
    flat.sort()
    traj, t = val_traj[flat // n_states], flat % n_states
    fit_traj = val_traj[: len(val_traj) // 2]
    return {
        "traj": traj.astype(np.int64),
        "t": t.astype(np.int64),
        "positions": np.asarray(ds.positions[traj, t], dtype=np.float32),
        "angles": np.asarray(ds.angles[traj, t], dtype=np.float32),
        "probe_fit": np.isin(traj, fit_traj),
    }


def probe_r2(embeddings: np.ndarray, positions: np.ndarray, fit: np.ndarray) -> float:
    """R^2 (averaged over x and y) of a linear map embeddings -> position, scored on ``~fit``."""
    x = embeddings.astype(np.float64)
    reg = LinearRegression().fit(x[fit], positions[fit])
    return float(r2_score(positions[~fit], reg.predict(x[~fit])))


def embedding_metrics(emb: np.ndarray, fixed: dict[str, np.ndarray]) -> dict:
    sv = np.linalg.svd(emb - emb.mean(axis=0), compute_uv=False).astype(np.float32)
    sv_raw = np.linalg.svd(emb, compute_uv=False).astype(np.float32)
    return {
        "singular_values": sv,
        "singular_values_raw": sv_raw,
        "std": float(emb.std(axis=0).mean()),
        "eff_rank": rankme(sv),
        "probe_r2": probe_r2(emb, fixed["positions"], fixed["probe_fit"]),
    }


@torch.no_grad()
def embed(model: JEPA, frames: torch.Tensor, batch: int = 500) -> np.ndarray:
    out = [model.encoder(frames[i : i + batch]).float().cpu() for i in range(0, len(frames), batch)]
    return torch.cat(out).numpy().astype(np.float32)


def build_model(config: TrainConfig, action_dim: int = 2, image_size: int = 64) -> JEPA:
    """The JEPA of ``config`` at its initialization (on CPU), seeded by ``config.seed``.

    The one place the model is built: :func:`train` starts from it, and any analysis that
    needs the initial weights of a run (phase diagrams) calls it with the same config.
    """
    torch.manual_seed(config.seed)
    return JEPA(
        latent_dim=config.latent_dim,
        action_dim=action_dim,
        image_size=image_size,
        encoder_width=config.encoder_width,
        predictor_hidden=config.predictor_hidden,
        predictor_alpha=config.predictor_alpha,
        predictor_residual=config.predictor_residual,
        ema_momentum=config.ema_momentum,
    )


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n")


def train(config: TrainConfig) -> TrainResult:
    """Train one model; save its run directory when ``config.save``; return its metrics."""
    get_regularizer(config.regularizer)  # fail fast on an unknown name
    device = pick_device(config.device)
    ds_path = Path(config.dataset) if config.dataset else data_dir() / "mazes" / config.map
    ds = load_dataset(ds_path)
    if ds.meta["map"] != config.map:
        raise ValueError(f"dataset {ds_path} is map {ds.meta['map']!r}, not {config.map!r}")
    n_traj, n_states = ds.frames.shape[:2]
    if config.horizon >= n_states:
        raise ValueError(f"horizon {config.horizon} needs trajectories longer than {n_states}")
    train_traj, val_traj = split_trajectories(n_traj, config.val_fraction)
    fixed = fixed_set(ds, val_traj, config.fixed_set_size, config.fixed_set_seed)
    schedule = checkpoint_steps(config.steps, config.n_checkpoints)

    frames = torch.from_numpy(np.asarray(ds.frames[train_traj])).to(device)
    actions = torch.from_numpy(np.asarray(ds.actions[train_traj])).to(device)
    fixed_frames = torch.from_numpy(np.asarray(ds.frames[fixed["traj"], fixed["t"]])).to(device)

    rng = np.random.default_rng(config.seed)
    model = build_model(config, action_dim=actions.shape[-1], image_size=frames.shape[-1])
    model = model.to(device)
    params = [*model.encoder.parameters(), *model.predictor.parameters()]
    opt = torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay)

    run_dir = tmp_dir = None
    if config.save:
        run_dir = Path(config.out_dir) if config.out_dir else data_dir() / "runs" / config.name()
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = run_dir.with_name(f".{run_dir.name}.tmp-{os.getpid()}")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir()
        meta = {
            "format_version": RUN_FORMAT_VERSION,
            "name": config.name(),
            "device": str(device),
            "dataset_path": str(ds_path),
            "checkpoint_steps": schedule,
            "config": asdict(config),
        }
        _write_json(tmp_dir / "config.json", meta)
        np.savez(tmp_dir / "fixed_set.npz", **fixed)

    horizon = config.horizon
    offsets = torch.arange(horizon + 1, device=device)
    checkpoints: list[dict] = []
    running: dict[str, torch.Tensor] = {}
    n_running = 0
    start = time.perf_counter()

    def checkpoint(step: int) -> None:
        nonlocal running, n_running
        emb = embed(model, fixed_frames)
        metrics = embedding_metrics(emb, fixed)
        losses = {
            k: (float(running[k]) / n_running if n_running else float("nan"))
            for k in ("loss", "pred", "reg")
        }
        running, n_running = {}, 0
        scalars = {k: v for k, v in metrics.items() if not k.startswith("singular")}
        record = {"step": step, "seconds": time.perf_counter() - start, **scalars, **losses}
        checkpoints.append(record)
        if tmp_dir is not None:
            stem = tmp_dir / f"step_{step:06d}"
            np.savez(stem.with_suffix(".npz"), step=step, embeddings=emb, **metrics, **losses)
            if config.save_weights:
                torch.save(model.state_dict(), stem.with_suffix(".pt"))

    next_ckpt = iter(schedule)
    due = next(next_ckpt)
    for step in range(config.steps + 1):
        if step == due:
            checkpoint(step)
            due = next(next_ckpt, -1)
        if step == config.steps:
            break
        n = torch.from_numpy(rng.integers(0, len(train_traj), config.batch_size)).to(device)
        t = torch.from_numpy(rng.integers(0, n_states - horizon, config.batch_size)).to(device)
        idx_t = t[:, None] + offsets
        batch_frames = frames[n[:, None], idx_t]
        batch_actions = actions[n[:, None], idx_t[:, :horizon]]
        loss, logs = jepa_loss(
            model,
            batch_frames,
            batch_actions,
            config.regularizer,
            config.regularizer_kwargs,
            config.stop_grad,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        model.update_target()
        for k in ("loss", "pred", "reg"):
            running[k] = running.get(k, 0.0) + logs[k]
        n_running += 1

    seconds = time.perf_counter() - start
    if run_dir is not None and tmp_dir is not None:
        _write_json(
            tmp_dir / "metrics.json",
            {"device": str(device), "seconds": seconds, "checkpoints": checkpoints},
        )
        old = run_dir.with_name(f".{run_dir.name}.old-{os.getpid()}")
        if run_dir.exists():
            run_dir.rename(old)
        tmp_dir.rename(run_dir)
        shutil.rmtree(old, ignore_errors=True)
    return TrainResult(
        config=asdict(config),
        run_dir=str(run_dir) if run_dir is not None else None,
        device=str(device),
        seconds=seconds,
        checkpoints=checkpoints,
    )


@dataclass
class Run:
    """A saved run directory (format in the module docstring)."""

    path: Path
    meta: dict
    fixed: dict[str, np.ndarray]
    steps: list[int]
    metrics: dict

    def checkpoint(self, step: int) -> dict[str, np.ndarray]:
        with np.load(self.path / f"step_{step:06d}.npz") as f:
            return {k: f[k] for k in f.files}


def load_run(path: Path) -> Run:
    path = Path(path)
    meta = json.loads((path / "config.json").read_text())
    if meta["format_version"] != RUN_FORMAT_VERSION:
        raise ValueError(f"run format {meta['format_version']}, expected {RUN_FORMAT_VERSION}")
    with np.load(path / "fixed_set.npz") as f:
        fixed = {k: f[k] for k in f.files}
    metrics = json.loads((path / "metrics.json").read_text())
    return Run(path, meta, fixed, list(meta["checkpoint_steps"]), metrics)


def load_model(run: Run, step: int, image_size: int, action_dim: int = 2) -> JEPA:
    """The JEPA of a run's checkpoint ``step`` (``step_<s>.pt``), on the CPU, in eval mode.

    Built by :func:`build_model` from the run's config, so a saved checkpoint is read back
    into exactly the model that was trained. ``image_size`` is the side of the dataset's
    frames, ``action_dim`` the width of its actions.
    """
    model = build_model(TrainConfig(**run.meta["config"]), action_dim, image_size)
    state = torch.load(run.path / f"step_{step:06d}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()
