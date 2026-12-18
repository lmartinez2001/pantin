"""Point cloud -> triplane encoder (PVCNN block, scatter onto three planes, 3D-aware UNet).

Plane convention (PLANE_AXES in triplane_sample.py): planes are stacked (xy, yz, xz), a plane is
(C, R, R) indexed [row = second axis, col = first axis], and the sampler reads it with grid
coordinates (first axis, second axis). Trained checkpoints depend on this order.
"""

import torch

from .pc_encoder import PVCNNEncoder
from .pvconv import scatter_add
from .triplane_sample import PLANE_AXES
from .unet_3daware import UNetTriplane3dAware


def plane_cells(xyz, resolution):
    """Flat cell of every point on each plane: xyz (B, N, 3) in [-0.5, 0.5] -> (3, B, N) int64."""
    cells = []
    for axes in PLANE_AXES:
        xy = xyz[:, :, list(axes)] / (1 + 1e-5) + 0.5  # (B, N, 2) in [0, 1]
        cell = (xy * resolution).long().clamp_(0, resolution - 1)
        cells.append(cell[:, :, 0] + resolution * cell[:, :, 1])
    return torch.stack(cells)


def scatter_mean_planes(cells, counts, c, resolution):
    """Mean of the per-point features c (B, C, N) over each plane cell -> (B, 3, C, R, R) fp32; empty
    cells stay zero. cells (3, B, N) from plane_cells, counts (3, B, 1, R*R) fp32 occupancy. The sum /
    count form gives scatter_reduce(mean)'s bits without its per-channel count passes. The sums are
    fp32 whatever the trainer precision: a bf16 sum of up to N / R^2 points per cell would lose them."""
    c = c.float()
    B, C, _ = c.shape
    planes = []
    for cell, count in zip(cells, counts, strict=True):
        sums = c.new_zeros(B, C, resolution**2)
        scatter_add(sums, 2, cell.unsqueeze(1).expand(-1, C, -1), c)
        planes.append(sums / count.clamp_min(1.0))
    return torch.stack(planes, dim=1).view(B, 3, C, resolution, resolution)


class TriPlanePC2Encoder(torch.nn.Module):
    """Point cloud -> (B, 3, C, R, R) triplane, ConvOccNet-style.

    cfg keys: z_triplane_channels (C), z_triplane_resolution (R), unet_cfg. Input xyz is expected in
    [shape_min, shape_min + shape_length].
    """

    def __init__(self, cfg, shape_min=-1.0, shape_length=2.0):
        super().__init__()
        self.shape_min = shape_min
        self.shape_length = shape_length
        self.z_triplane_resolution = cfg.z_triplane_resolution
        # Encoder input is cat[xyz, pc]: the normalized and the raw coordinates.
        self.pc_encoder = PVCNNEncoder(cfg.z_triplane_channels, in_channels=6)
        self.unet_encoder = UNetTriplane3dAware(
            out_channels=cfg.z_triplane_channels,
            in_channels=cfg.z_triplane_channels,
            depth=cfg.unet_cfg.depth,
            start_filts=cfg.unet_cfg.start_hidden_channels,
        )

    def normalized(self, pc):
        """pc (B, N, 3) -> xyz (B, N, 3) in [-0.5, 0.5]."""
        return (pc - self.shape_min) / self.shape_length - 0.5

    def cells(self, pc):
        """Plane cells (3, B, N) int64 and their occupancy (3, B, 1, R*R) fp32 of pc (B, N, 3)."""
        res = self.z_triplane_resolution
        cells = plane_cells(self.normalized(pc), res)
        ones = pc.new_ones(1, 1, pc.shape[1], dtype=torch.float32).expand(
            3, pc.shape[0], 1, -1
        )
        counts = pc.new_zeros(3, pc.shape[0], 1, res**2, dtype=torch.float32)
        counts.scatter_add_(3, cells.unsqueeze(2), ones)
        return cells, counts

    def scatter_planes(self, cells, counts, feats):
        """Per-point features feats (B, C, N) -> plane means (B, 3, C, R, R) on cells / counts of cells()."""
        return scatter_mean_planes(cells, counts, feats, self.z_triplane_resolution)

    def forward(self, pc, cells, counts):
        """pc (B, N, 3) with its cells / counts -> (B, 3, C, R, R)."""
        feats = self.pc_encoder(
            torch.cat([self.normalized(pc), pc], dim=-1)
        )  # (B, C, N)
        return self.unet_encoder(self.scatter_planes(cells, counts, feats))
