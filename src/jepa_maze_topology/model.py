"""A small action-conditioned JEPA: convolutional encoder, action-conditioned predictor.

The encoder maps one top-down frame (uint8, S x S, S = 64) to a latent vector of size
``latent_dim``. The predictor maps a latent and an action to the next latent, and is rolled
out over H steps during training (:func:`jepa_maze_topology.losses.jepa_loss`).

The target of the prediction is the latent of the true next frame, given by a target
encoder: with ``ema_momentum = 0`` the target encoder *is* the online encoder, under a stop
gradient (no extra copy); with ``ema_momentum = m > 0`` it is a separate copy updated after
each optimizer step as ``target = m * target + (1 - m) * online``.

No normalization layer anywhere, so nothing but the regularizer keeps the latent from
collapsing to a constant.
"""

from __future__ import annotations

import copy

import torch
from torch import nn


class Encoder(nn.Module):
    """Frames (..., S, S) uint8 or float in [0, 255] -> latents (..., latent_dim)."""

    def __init__(self, latent_dim: int = 32, image_size: int = 64, width: int = 32):
        super().__init__()
        if image_size % 16:
            raise ValueError(f"image_size must be a multiple of 16, got {image_size}")
        chans = [1, width, 2 * width, 2 * width, 4 * width]
        layers: list[nn.Module] = []
        for c_in, c_out in zip(chans[:-1], chans[1:], strict=True):
            layers += [nn.Conv2d(c_in, c_out, 4, stride=2, padding=1), nn.GELU()]
        self.conv = nn.Sequential(*layers)
        self.head = nn.Linear(chans[-1] * (image_size // 16) ** 2, latent_dim)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        lead = frames.shape[:-2]
        x = frames.reshape(-1, 1, *frames.shape[-2:]).float() / 255.0
        z = self.head(self.conv(x).flatten(1))
        return z.reshape(*lead, -1)


class Predictor(nn.Module):
    """(latent, action) -> next latent; an MLP, optionally residual (z + MLP(z, a)).

    ``alpha`` scales every weight and bias of the MLP at initialization (``alpha = 1``: the
    PyTorch default initialization), as the predictor initialization scale of Drive vs Decay.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        action_dim: int = 2,
        hidden: int = 256,
        alpha: float = 1.0,
        residual: bool = False,
    ):
        super().__init__()
        self.residual = residual
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, latent_dim),
        )
        with torch.no_grad():
            for p in self.net.parameters():
                p.mul_(alpha)

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        out = self.net(torch.cat([z, action], dim=-1))
        return z + out if self.residual else out

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """``z0`` (B, D), ``actions`` (B, H, A) -> predicted latents (B, H, D) of steps 1..H."""
        preds, z = [], z0
        for k in range(actions.shape[1]):
            z = self(z, actions[:, k])
            preds.append(z)
        return torch.stack(preds, dim=1)


class JEPA(nn.Module):
    """Online encoder, predictor and target encoder (a copy only when ``ema_momentum > 0``)."""

    def __init__(
        self,
        latent_dim: int = 32,
        action_dim: int = 2,
        image_size: int = 64,
        encoder_width: int = 32,
        predictor_hidden: int = 256,
        predictor_alpha: float = 1.0,
        predictor_residual: bool = False,
        ema_momentum: float = 0.0,
    ):
        super().__init__()
        if not 0.0 <= ema_momentum < 1.0:
            raise ValueError(f"ema_momentum must be in [0, 1), got {ema_momentum}")
        self.ema_momentum = ema_momentum
        self.encoder = Encoder(latent_dim, image_size, encoder_width)
        self.predictor = Predictor(
            latent_dim, action_dim, predictor_hidden, predictor_alpha, predictor_residual
        )
        self.target_encoder: Encoder | None = None
        if ema_momentum > 0:
            self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False)

    def encode_target(self, frames: torch.Tensor) -> torch.Tensor:
        """Target latents, always without gradient."""
        with torch.no_grad():
            enc = self.target_encoder if self.target_encoder is not None else self.encoder
            return enc(frames)

    @torch.no_grad()
    def update_target(self) -> None:
        """EMA step of the target encoder; nothing to do when ``ema_momentum = 0``."""
        if self.target_encoder is None:
            return
        m = self.ema_momentum
        for t, o in zip(self.target_encoder.parameters(), self.encoder.parameters(), strict=True):
            t.mul_(m).add_(o.detach(), alpha=1 - m)
