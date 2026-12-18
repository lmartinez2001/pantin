# After PVCNN (mit-han-lab/pvcnn, MIT) with NVIDIA's modifications (Apache 2.0).
import torch
from torch import nn

from .pvconv import PVConv


class PVCNNEncoder(nn.Module):
    """One point-voxel block at voxel resolution 32 -> per-point features (B, C, N).

    PartField's encoder stacks three blocks (C x 32, 128 x 16 x 2, 256 x 8) but only reads the first
    one's output; the rest is dropped here, so a PartField checkpoint loads its block 0 only.
    """

    def __init__(self, feat_dim, in_channels=3):
        super().__init__()
        # Zero padding rounds the input width up to a multiple of 4 (3 -> 4, 6 -> 8, 9 -> 12).
        self.append_channel = (-in_channels) % 4
        self.encoder = nn.ModuleList(
            [
                PVConv(
                    in_channels + self.append_channel,
                    feat_dim,
                    kernel_size=3,
                    resolution=32,
                )
            ]
        )

    def forward(self, input_pc):
        """input_pc (B, N, C_in) with xyz first, scaled to [-0.5, 0.5] -> (B, C, N)."""
        features = input_pc.permute(0, 2, 1) * 2  # (B, C_in, N), xyz in [-1, 1]
        coords = features[:, :3, :]  # (B, 3, N)
        features = torch.nn.functional.pad(features, (0, 0, 0, self.append_channel))
        return self.encoder[0](features, coords)
