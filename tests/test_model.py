import json

import numpy as np
import pytest
import torch

from jepa_maze_topology.analysis import rankme
from jepa_maze_topology.data import generate, save_dataset
from jepa_maze_topology.env import MAPS
from jepa_maze_topology.losses import REGULARIZERS, get_regularizer, jepa_loss, register, vicreg
from jepa_maze_topology.model import JEPA, Encoder, Predictor
from jepa_maze_topology.train import (
    TrainConfig,
    checkpoint_steps,
    fixed_set,
    load_run,
    split_trajectories,
    train,
)


def test_encoder_and_predictor_shapes():
    enc = Encoder(latent_dim=8, image_size=64, width=4)
    frames = torch.randint(0, 256, (3, 5, 64, 64), dtype=torch.uint8)
    z = enc(frames)
    assert z.shape == (3, 5, 8)
    pred = Predictor(latent_dim=8, hidden=16)
    out = pred.rollout(z[:, 0], torch.zeros(3, 4, 2))
    assert out.shape == (3, 4, 8)


def test_predictor_alpha_scales_initialization():
    torch.manual_seed(0)
    a = Predictor(latent_dim=4, hidden=8, alpha=1.0)
    torch.manual_seed(0)
    b = Predictor(latent_dim=4, hidden=8, alpha=0.1)
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        torch.testing.assert_close(pb, 0.1 * pa)


def test_stop_gradient_target_is_the_online_encoder_without_grad():
    model = JEPA(latent_dim=4, encoder_width=4, predictor_hidden=8, ema_momentum=0.0)
    assert model.target_encoder is None
    frames = torch.randint(0, 256, (2, 64, 64), dtype=torch.uint8)
    target = model.encode_target(frames)
    assert not target.requires_grad
    torch.testing.assert_close(target, model.encoder(frames).detach())


def test_ema_target_moves_toward_online():
    model = JEPA(latent_dim=4, encoder_width=4, predictor_hidden=8, ema_momentum=0.9)
    with torch.no_grad():
        for p in model.encoder.parameters():
            p.add_(1.0)
    before = [p.clone() for p in model.target_encoder.parameters()]
    model.update_target()
    for b, t, o in zip(
        before, model.target_encoder.parameters(), model.encoder.parameters(), strict=True
    ):
        torch.testing.assert_close(t, 0.9 * b + 0.1 * o)


def test_regularizer_registry():
    assert {"none", "vicreg"} <= set(REGULARIZERS)
    with pytest.raises(KeyError):
        get_regularizer("nope")
    with pytest.raises(ValueError):
        register("vicreg")(vicreg)


def test_vicreg_penalizes_collapse():
    torch.manual_seed(0)
    spread = torch.randn(256, 8)
    collapsed = 1e-4 * torch.randn(256, 8)
    assert vicreg(collapsed)[0] > 10 * vicreg(spread)[0]


def test_jepa_loss_gradients_and_stop_grad():
    model = JEPA(latent_dim=4, encoder_width=4, predictor_hidden=8)
    frames = torch.randint(0, 256, (2, 4, 64, 64), dtype=torch.uint8)
    actions = torch.zeros(2, 3, 2)
    loss, logs = jepa_loss(model, frames, actions, "vicreg")
    loss.backward()
    assert set(logs) >= {"loss", "pred", "reg", "reg_var", "reg_cov"}
    assert all(p.grad is not None for p in model.parameters())
    ema = JEPA(latent_dim=4, encoder_width=4, predictor_hidden=8, ema_momentum=0.5)
    with pytest.raises(ValueError):
        jepa_loss(ema, frames, actions, stop_grad=False)


def test_checkpoint_steps_are_log_spaced_from_zero():
    steps = checkpoint_steps(3000, 30)
    assert steps[0] == 0 and steps[1] == 1 and steps[-1] == 3000
    assert len(steps) >= 31 and steps == sorted(set(steps))
    assert checkpoint_steps(5, 30) == [0, 1, 2, 3, 4, 5]


def test_fixed_set_depends_only_on_the_dataset():
    ds = generate(MAPS["pillar"], seed=0, n_traj=10, steps=8)
    _, val = split_trajectories(10, 0.2)
    a, b = fixed_set(ds, val, 12, seed=0), fixed_set(ds, val, 12, seed=0)
    assert np.array_equal(a["traj"], b["traj"]) and np.array_equal(a["t"], b["t"])
    assert set(a["traj"]) <= set(val)
    assert a["probe_fit"].any() and (~a["probe_fit"]).any()


def test_train_writes_the_documented_run(tmp_path):
    ds_path = tmp_path / "mazes" / "pillar"
    save_dataset(generate(MAPS["pillar"], seed=0, n_traj=12, steps=10), ds_path)
    cfg = TrainConfig(
        map="pillar",
        regularizer="vicreg",
        steps=6,
        batch_size=4,
        horizon=2,
        n_checkpoints=3,
        fixed_set_size=20,
        latent_dim=4,
        encoder_width=4,
        predictor_hidden=8,
        dataset=str(ds_path),
        out_dir=str(tmp_path / "run"),
        device="cpu",
    )
    result = train(cfg)
    run = load_run(tmp_path / "run")
    assert run.steps == [0, 1, 2, 6] == [c["step"] for c in result.checkpoints]
    assert run.meta["config"]["regularizer"] == "vicreg"
    assert len(run.fixed["traj"]) == 20
    ckpt = run.checkpoint(6)
    assert int(ckpt["step"]) == 6
    assert ckpt["embeddings"].shape == (20, 4)
    assert ckpt["singular_values"].shape == (4,)
    # one RankMe formula: the eff_rank written at training time is analysis.rankme exactly
    assert float(ckpt["eff_rank"]) == rankme(ckpt["singular_values"])
    assert result.checkpoints[-1]["eff_rank"] == float(ckpt["eff_rank"])
    assert np.isnan(run.checkpoint(0)["loss"])
    assert (tmp_path / "run" / "step_000006.pt").exists()
    metrics = json.loads((tmp_path / "run" / "metrics.json").read_text())
    assert len(metrics["checkpoints"]) == 4
    assert not list(tmp_path.glob(".run.tmp-*"))


def test_train_without_saving_and_variant_names(tmp_path):
    ds_path = tmp_path / "pillar"
    save_dataset(generate(MAPS["pillar"], seed=0, n_traj=12, steps=10), ds_path)
    cfg = TrainConfig(
        regularizer="none",
        stop_grad=False,
        steps=2,
        batch_size=4,
        horizon=2,
        fixed_set_size=20,
        latent_dim=4,
        encoder_width=4,
        predictor_hidden=8,
        dataset=str(ds_path),
        save=False,
        device="cpu",
    )
    assert cfg.name() == "pillar-none-nosg-s0"
    result = train(cfg)
    assert result.run_dir is None and result.final["step"] == 2
