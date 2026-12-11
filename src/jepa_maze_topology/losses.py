"""JEPA prediction loss and pluggable regularizers of the latent.

A regularizer is a function ``(z, **weights) -> (loss, logs)``: ``z`` is a (N, D) batch of
online latents (with gradient), ``loss`` a scalar tensor, ``logs`` a dict of detached
scalar tensors (no device sync per step; the caller turns them into floats when it logs).
It is registered by name with :func:`register` and chosen by that name in the training config
(``regularizer`` and ``regularizer_kwargs``), so a new one (SVReg, ...) is one decorated
function here and nothing else.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from jepa_maze_topology.model import JEPA

Regularizer = Callable[..., tuple[torch.Tensor, dict[str, torch.Tensor]]]
REGULARIZERS: dict[str, Regularizer] = {}


def register(name: str) -> Callable[[Regularizer], Regularizer]:
    def decorator(fn: Regularizer) -> Regularizer:
        if name in REGULARIZERS:
            raise ValueError(f"regularizer {name!r} already registered")
        REGULARIZERS[name] = fn
        return fn

    return decorator


def get_regularizer(name: str) -> Regularizer:
    if name not in REGULARIZERS:
        raise KeyError(f"unknown regularizer {name!r}, known: {sorted(REGULARIZERS)}")
    return REGULARIZERS[name]


@register("none")
def no_regularizer(z: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Nothing: the prediction loss alone, whose trivial minimum is a constant latent."""
    return z.new_zeros(()), {}


@register("vicreg")
def vicreg(
    z: torch.Tensor,
    var_weight: float = 25.0,
    cov_weight: float = 1.0,
    std_target: float = 1.0,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Variance and covariance terms of VICReg (Bardes et al. 2022) on one batch of latents.

    Variance: hinge ``mean(relu(std_target - std_d))`` over dimensions d; covariance: sum of
    squared off-diagonal entries of the covariance matrix, divided by D. The invariance term
    of VICReg is the JEPA prediction loss itself.
    """
    n, d = z.shape
    zc = z - z.mean(dim=0)
    std = torch.sqrt(zc.var(dim=0) + eps)
    var_loss = F.relu(std_target - std).mean()
    cov = zc.T @ zc / (n - 1)
    off = cov - torch.diag(torch.diagonal(cov))
    cov_loss = off.pow(2).sum() / d
    loss = var_weight * var_loss + cov_weight * cov_loss
    return loss, {"var": var_loss.detach(), "cov": cov_loss.detach()}


def jepa_loss(
    model: JEPA,
    frames: torch.Tensor,
    actions: torch.Tensor,
    regularizer: str = "none",
    regularizer_kwargs: dict | None = None,
    stop_grad: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Loss on a batch of sequences: ``frames`` (B, H+1, S, S), ``actions`` (B, H, A).

    The predictor, started from the online latent of frame 0, is rolled out over the H
    actions; each predicted latent is compared (mean squared error) to the target latent of
    the true frame. ``stop_grad = False`` (only with ``ema_momentum = 0``) lets the gradient
    flow into the targets as well. The regularizer sees the online latents of all H+1 frames.
    """
    z = model.encoder(frames)  # (B, H+1, D)
    if stop_grad:
        target = model.encode_target(frames[:, 1:])
    elif model.target_encoder is None:
        target = z[:, 1:]
    else:
        raise ValueError("stop_grad=False needs ema_momentum=0 (no separate target encoder)")
    pred = model.predictor.rollout(z[:, 0], actions)
    pred_loss = F.mse_loss(pred, target)
    reg_loss, reg_logs = get_regularizer(regularizer)(
        z.reshape(-1, z.shape[-1]), **(regularizer_kwargs or {})
    )
    loss = pred_loss + reg_loss
    logs = {"loss": loss.detach(), "pred": pred_loss.detach(), "reg": reg_loss.detach()}
    logs.update({f"reg_{k}": v for k, v in reg_logs.items()})
    return loss, logs
