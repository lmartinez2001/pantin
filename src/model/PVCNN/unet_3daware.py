"""Rolled 3D-aware triplane UNet (RODIN-style cross-plane pooling), after PartField.

The three planes travel rolled, (B, C, 3 * H, W): the 3x3 convs and GroupNorms see them as one
image (so a plane's border rows touch the next plane's: inherited from PartField, where the trained
weights expect it), pooling unrolls them first, and the 1x1 cross-plane conv reads each plane with
the two others pooled onto it. Module and attribute names are PartField's: its checkpoint loads here.
"""

import einops
import torch
import torch.nn as nn
from torch.nn import init


def conv3x3(in_channels, out_channels):
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)


def conv1x1(in_channels, out_channels):
    return nn.Conv2d(in_channels, out_channels, kernel_size=1)


def Normalize(in_channels, n_groups=32):
    return nn.GroupNorm(num_groups=min(in_channels, n_groups), num_channels=in_channels, eps=1e-6, affine=True)  # fmt: skip


def nonlinearity(x):
    # Swish, written as PartField trained it (not bitwise F.silu).
    return x * torch.sigmoid(x)


def roll_triplanes(triplanes):
    """[(B, C, H, W)] * 3 -> (B, C, 3 * H, W)."""
    return einops.rearrange(torch.stack(triplanes, dim=2), "b c tri h w -> b c (tri h) w", tri=3)  # fmt: skip


def unroll_triplanes(rolled):
    """(B, C, 3 * H, W) -> [(B, C, H, W)] * 3."""
    return torch.unbind(einops.rearrange(rolled, "b c (tri h) w -> b c tri h w", tri=3), dim=2)  # fmt: skip


class ConvTriplane3dAware(nn.Module):
    """1x1 convolution per plane over `[plane, mean-pooled other two planes]` in PartField's axis convention."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.plane_convs = nn.ModuleList([conv1x1(3 * in_channels, out_channels) for _ in range(3)])  # fmt: skip

    def forward(self, triplanes):
        """[(B, Ci, H, W)] * 3 in (xy, yz, xz) order -> [(B, Co, H, W)] * 3."""
        inps = list(triplanes)
        inps[2] = inps[2].transpose(2, 3)  # (xz) read as (zx)
        outs = [None] * 3
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            ifeat = inps[i]
            jpool = (
                inps[j]
                .mean(dim=3, keepdim=True)
                .transpose(2, 3)
                .expand(-1, -1, ifeat.size(2), -1)
            )  # (B, C, 1, k) -> (B, C, j, k)
            kpool = (
                inps[k]
                .mean(dim=2, keepdim=True)
                .transpose(2, 3)
                .expand(-1, -1, -1, ifeat.size(3))
            )  # (B, C, j, 1) -> (B, C, j, k)
            outs[i] = self.plane_convs[i](torch.cat([ifeat, jpool, kpool], dim=1))
        outs[2] = outs[2].transpose(2, 3)
        return outs


class Upsample(nn.Module):
    def forward(self, x):
        return nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")


class Downsample(nn.Module):
    def forward(self, x):
        return nn.functional.avg_pool2d(x, kernel_size=2, stride=2)


class ResnetBlock3dAware(nn.Module):
    """norm-swish-conv3x3, norm-swish-1x1 cross-plane conv, norm-swish-conv3x3, plus a (1x1-projected)
    shortcut; rolled in, rolled out."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.norm1 = Normalize(in_channels)
        self.conv1 = conv3x3(in_channels, out_channels)
        self.norm_mid = Normalize(out_channels)
        self.conv_3daware = ConvTriplane3dAware(out_channels, out_channels)
        self.norm2 = Normalize(out_channels)
        self.conv2 = conv3x3(out_channels, out_channels)
        if in_channels != out_channels:
            self.nin_shortcut = conv1x1(in_channels, out_channels)

    def forward(self, x):
        h = self.conv1(nonlinearity(self.norm1(x)))
        h = roll_triplanes(self.conv_3daware(unroll_triplanes(nonlinearity(self.norm_mid(h)))))  # fmt: skip
        h = self.conv2(nonlinearity(self.norm2(h)))
        if self.in_channels != self.out_channels:
            x = self.nin_shortcut(x)
        return x + h


class DownConv3dAware(nn.Module):
    """Resnet block, then (unless the last level) a 2x average pool per plane."""

    def __init__(self, in_channels, out_channels, downsample):
        super().__init__()
        self.block = ResnetBlock3dAware(in_channels, out_channels)
        self.do_downsample = downsample
        self.downsample = Downsample()

    def forward(self, x):
        """rolled x -> (pooled rolled x, the block output before pooling)."""
        x = self.block(x)
        before_pool = x
        if self.do_downsample:
            # pool each plane on its own: planes become channels so the pool never crosses them
            x = einops.rearrange(x, "b c (tri h) w -> b (c tri) h w", tri=3)
            x = self.downsample(x)
            x = einops.rearrange(x, "b (c tri) h w -> b c (tri h) w", tri=3)
        return x, before_pool


class UpConv3dAware(nn.Module):
    """2x nearest upsample of the decoder path, concat with the encoder skip, norm, resnet block (whose own
    norm1 follows: two GroupNorms back to back, PartField's structure, kept for its trained weights)."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.upsample = Upsample()
        self.norm1 = Normalize(in_channels + out_channels)
        self.block = ResnetBlock3dAware(in_channels + out_channels, out_channels)

    def forward(self, from_down, from_up):
        x = torch.cat((self.upsample(from_up), from_down), 1)
        return self.block(self.norm1(x))


class UNetTriplane3dAware(nn.Module):
    """(B, 3, Cin, H, W) -> (B, 3, Cout, H, W): `depth` levels of width start_filts * 2^i."""

    def __init__(self, out_channels, in_channels, depth, start_filts):
        super().__init__()
        self.down_convs = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        outs = in_channels
        for i in range(depth):
            ins, outs = outs, start_filts * 2**i
            self.down_convs.append(DownConv3dAware(ins, outs, downsample=i < depth - 1))
        for _ in range(depth - 1):
            ins, outs = outs, outs // 2
            self.up_convs.append(UpConv3dAware(ins, outs))
        self.norm_out = Normalize(outs)
        self.conv_final = conv1x1(outs, out_channels)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.xavier_normal_(m.weight)
                init.constant_(m.bias, 0)

    def forward(self, x):
        x = einops.rearrange(x, "b tri c h w -> b c (tri h) w", tri=3)
        encoder_outs = []
        for module in self.down_convs:
            x, before_pool = module(x)
            encoder_outs.append(before_pool)
        for i, module in enumerate(self.up_convs):
            x = module(encoder_outs[-(i + 2)], x)
        x = self.conv_final(nonlinearity(self.norm_out(x)))
        return einops.rearrange(x, "b c (tri h) w -> b tri c h w", tri=3)
