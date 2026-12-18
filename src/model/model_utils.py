"""Shared lightweight neural building blocks and feature/limit-head helpers."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def fourier_encode(points: torch.Tensor, n_bands: int) -> torch.Tensor:
    """Per-coordinate Fourier features `[sin(2^k pi x), cos(2^k pi x)]` for `k < n_bands`.

    Args:
        points: Coordinates of shape `(..., 3)` in `[-1, 1]`.
        n_bands: Number of frequency octaves.

    Returns:
        Float32 tensor of shape `(..., 6 * n_bands)`.
    """
    freqs = (
        torch.pow(2.0, torch.arange(n_bands, device=points.device, dtype=torch.float32))
        * math.pi
    )
    angles = points.float().unsqueeze(-1) * freqs  # (..., 3, L)
    enc = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (..., 3, 2L)
    return enc.flatten(-2)


class Fp32Sequential(nn.Sequential):
    """`nn.Sequential` whose forward pass always executes in fp32 with autocast disabled."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            return super().forward(x.float())


def split_point_features(
    cfg: Any, feats: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Split triplane features `(..., C)` into `(identity_features, pose_code_or_none)`."""
    if cfg.loss.use_pose_code:
        dim = int(cfg.pose_code_dim)
        return feats[..., :-dim], feats[..., -dim:]
    return feats, None


def limits_from_head(
    limit_head: nn.Module,
    pooled_embeddings: torch.Tensor,
    pooled_twists: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode signed flow-unit limit offsets `(lower <= 0, upper >= 0)` of shape `(G, 1)` each."""
    raw = limit_head(
        torch.cat(
            [pooled_embeddings, pooled_twists.to(pooled_embeddings.dtype)], dim=-1
        )
    )  # (G, 2)
    return -F.softplus(raw[:, :1]), F.softplus(raw[:, 1:])
