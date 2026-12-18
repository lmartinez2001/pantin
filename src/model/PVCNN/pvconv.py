# After PVCNN (mit-han-lab/pvcnn, MIT) with NVIDIA's modifications (Apache 2.0).
"""Point-voxel convolution: voxelize, two 3D convs, devoxelize, and a per-point MLP."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

import torch
import torch.nn.functional as F
from torch import nn

# Legacy module flag kept for backward compatibility; prefer `deterministic_scatter()`.
DETERMINISTIC = False
_DETERMINISTIC_CTX: ContextVar[bool] = ContextVar("pvconv_deterministic", default=False)


@contextmanager
def deterministic_scatter(enabled: bool = True) -> Iterator[None]:
    """Run CUDA float scatter-adds sequentially on CPU inside this scope for reproducible inference."""
    token = _DETERMINISTIC_CTX.set(enabled)
    try:
        yield
    finally:
        _DETERMINISTIC_CTX.reset(token)


def scatter_add(
    out: torch.Tensor, dim: int, index: torch.Tensor, src: torch.Tensor
) -> torch.Tensor:
    """In-place scatter-add with optional CPU index-order reduction for CUDA determinism."""
    if (DETERMINISTIC or _DETERMINISTIC_CTX.get()) and out.is_cuda:
        return out.copy_(out.cpu().scatter_add_(dim, index.cpu(), src.cpu()))
    return out.scatter_add_(dim, index, src)


def avg_voxelize(features, coords, resolution):
    """Mean of the point features (B, C, N) falling in each voxel of coords (B, 3, N) -> (B, C, R, R, R)."""
    b, c, _ = features.shape
    r = resolution
    out = torch.zeros(b, c + 1, r**3, device=features.device, dtype=torch.float)
    indices = coords[:, 0] * r * r + coords[:, 1] * r + coords[:, 2]  # (B, N)
    indices = indices.unsqueeze(dim=1).expand(-1, c + 1, -1).long()
    ones = torch.ones_like(features[:, :1])
    scatter_add(out, 2, indices, torch.cat([features, ones], dim=1))
    cnt = out[:, -1:, :]
    cnt = cnt.clamp_min(1.0)  # an empty voxel's sum is zero
    return (out[:, :-1, :] / cnt).view(b, c, r, r, r)


def trilinear_devoxelize(c, coords, r):
    """Sample voxel grid `c` `(B, C, R, R, R)` at voxel coordinates `coords` `(B, 3, N)` -> `(B, C, N)`.

    Preserves PartField's `grid_sample` axis ordering `(x, y, z) -> (z, y, x)` expected by pretrained weights.
    """
    coords = (coords * 2 + 1.0) / r - 1.0
    coords = coords.permute(0, 2, 1).reshape(c.shape[0], 1, 1, -1, 3)  # (B, 1, 1, N, 3)
    f = F.grid_sample(input=c, grid=coords, padding_mode="border", align_corners=False)
    return f.squeeze(dim=2).squeeze(dim=2)


class Voxelization(nn.Module):
    """Point coordinates in [-1, 1] -> voxel grid of mean features, plus the voxel coordinates."""

    def __init__(self, resolution):
        super().__init__()
        self.r = int(resolution)

    def forward(self, features, coords):
        with torch.no_grad():
            norm_coords = (coords + 1) / 2.0  # (B, 3, N) in [0, 1]
            norm_coords = torch.clamp(norm_coords * self.r, 0, self.r - 1)
            vox_coords = torch.round(norm_coords)
        return avg_voxelize(features, vox_coords, self.r), norm_coords

    def extra_repr(self):
        return f"resolution={self.r}"


class SharedMLP(nn.Module):
    """1x1 Conv1d + InstanceNorm + ReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 1),
            nn.InstanceNorm1d(out_channels),
            nn.ReLU(True),
        )

    def forward(self, x):
        return self.layers(x)


class PVConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, resolution):
        super().__init__()
        self.resolution = resolution
        self.voxelization = Voxelization(resolution)
        conv = lambda i, o: nn.Conv3d(i, o, kernel_size, padding=kernel_size // 2)
        self.voxel_layers = nn.Sequential(
            conv(in_channels, out_channels),
            nn.InstanceNorm3d(out_channels, eps=1e-4),
            nn.LeakyReLU(0.1, True),
            conv(out_channels, out_channels),
            nn.InstanceNorm3d(out_channels, eps=1e-4),
            nn.LeakyReLU(0.1, True),
        )
        self.point_features = SharedMLP(in_channels, out_channels)

    def forward(self, features, coords):
        """features (B, C, N), coords (B, 3, N) in [-1, 1] -> (B, C', N)."""
        voxel_features, voxel_coords = self.voxelization(
            features, coords
        )  # (B, C, R, R, R), (B, 3, N)
        voxel_features = self.voxel_layers(voxel_features)
        devoxel_features = trilinear_devoxelize(
            voxel_features, voxel_coords, self.resolution
        )  # (B, C', N)
        return devoxel_features + self.point_features(features)
