"""Triplane lookup: a fused forward and a deterministic backward, both bitwise PyTorch's arithmetic.

Forward: the three bilinear plane lookups of `sample_planes` (the reference, three F.grid_sample calls
summed) in one Triton launch, grid_sampler_2d op for op: unnormalize and clip the coordinate
(align_corners=True, border padding), floor, the four corner weights, then one FMA per corner in PyTorch's
order (nw, ne, sw, se; a corner outside the plane is skipped), the three plane sums added in plane order.
Bitwise the reference for fp32 and bf16 planes (bf16 is read as fp32, as autocast does), written in the
reference's (B, C, N) layout so downstream GEMMs see the same strides; 9.6 -> 6.8 ms at 100k x 448 on
an L40S.

Backward: F.grid_sample's CUDA backward scatters the 4 corner contributions of every point into the plane
with atomic adds: it was the largest kernel of the training step (365 ms at 100k points x 448 channels,
more than the whole transformer) and its summation order changes from run to run. Here it is a segment
sum: the 4 (cell, weight) pairs of every point are sorted by cell and one Triton program per cell
accumulates its pairs in a fixed order (by point index), each term a rounded product then a rounded add
with no FMA, which is PyTorch's own atomic-add arithmetic. The gradient is therefore bitwise
reproducible, equals PyTorch's wherever PyTorch's summation order is immaterial (a cell with at most two
contributions), and is one of PyTorch's possible outcomes elsewhere.
"""

import torch
import torch.nn.functional as F

if torch.cuda.is_available():
    import triton
    import triton.language as tl

# The one definition of the plane order: plane 0 holds (x, y), plane 1 (y, z), plane 2 (x, z).
PLANE_AXES = ((0, 1), (1, 2), (0, 2))


def plane_grids(pos):
    """pos (B, N, 3) -> the three plane coordinates (3, B, N, 2)."""
    return torch.stack([pos[..., list(axes)] for axes in PLANE_AXES])


def sample_planes(planes, pos):
    """planes (B, 3, C, R, R) read at pos (B, N, 3) -> (B, N, C), the three bilinear lookups summed."""
    feats = [
        F.grid_sample(
            plane, grid.unsqueeze(1), padding_mode="border", align_corners=True
        )
        for plane, grid in zip(planes.unbind(1), plane_grids(pos), strict=True)
    ]  # each (B, C, 1, N)
    return (feats[0] + feats[1] + feats[2]).squeeze(2).permute(0, 2, 1)


def bilinear_corners(grid, height, width):
    """PyTorch's corner indices and weights for grid (..., 2) in [-1, 1], align_corners=True, border.

    Returns cells (..., 4) int64 flat plane indices (-1 for a corner outside the plane) and weights
    (..., 4) float32, corners in the order nw, ne, sw, se.
    """
    x, y = grid[..., 0].float(), grid[..., 1].float()
    ix = ((x + 1) / 2) * (width - 1)
    iy = ((y + 1) / 2) * (height - 1)
    ix = torch.minimum(torch.clamp_min(ix, 0.0), ix.new_tensor(float(width - 1)))
    iy = torch.minimum(torch.clamp_min(iy, 0.0), iy.new_tensor(float(height - 1)))
    ix_nw, iy_nw = ix.floor(), iy.floor()
    ix_se, iy_se = ix_nw + 1, iy_nw + 1
    weights = torch.stack(
        [
            (ix_se - ix) * (iy_se - iy),  # nw
            (ix - ix_nw) * (iy_se - iy),  # ne
            (ix_se - ix) * (iy - iy_nw),  # sw
            (ix - ix_nw) * (iy - iy_nw),  # se
        ],
        dim=-1,
    )
    cx = torch.stack([ix_nw, ix_se, ix_nw, ix_se], dim=-1).long()
    cy = torch.stack([iy_nw, iy_nw, iy_se, iy_se], dim=-1).long()
    inside = (cx < width) & (cy < height)
    cells = torch.where(inside, cy * width + cx, torch.full_like(cx, -1))
    return cells, weights


if torch.cuda.is_available():

    @triton.jit
    def _corner(acc, planes_ptr, cell_base, iy, ix, w, R, inside):
        """acc += planes[cell_base + iy * R + ix] * w (one FMA) where the corner is inside the plane."""
        v = tl.load(
            planes_ptr + cell_base + iy[:, None] * R + ix[:, None],
            mask=inside,
            other=0.0,
        ).to(tl.float32)
        return tl.where(inside, tl.math.fma(v, w[:, None], acc), acc)

    @triton.jit
    def _plane_lookup(
        planes_ptr,
        plane_base,
        gx,
        gy,
        c_off,
        R,
        mask,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """One plane read at grid (gx, gy) for a block of points x channels -> [BLOCK_N, BLOCK_C] fp32."""
        last = (R - 1) * 1.0
        ix = tl.minimum(
            tl.maximum((gx + 1.0) * 0.5 * last, 0.0), last
        )  # unnormalize, clip
        iy = tl.minimum(tl.maximum((gy + 1.0) * 0.5 * last, 0.0), last)
        ix_nw, iy_nw = tl.floor(ix), tl.floor(iy)
        wx1, wy1 = ix - ix_nw, iy - iy_nw
        wx0, wy0 = (ix_nw + 1.0) - ix, (iy_nw + 1.0) - iy
        x0, y0 = ix_nw.to(tl.int32), iy_nw.to(tl.int32)
        x1, y1 = x0 + 1, y0 + 1
        cells = plane_base + c_off
        acc = tl.zeros([BLOCK_N, BLOCK_C], dtype=tl.float32)
        acc = _corner(acc, planes_ptr, cells, y0, x0, wx0 * wy0, R, mask)
        acc = _corner(
            acc, planes_ptr, cells, y0, x1, wx1 * wy0, R, mask & (x1 < R)[:, None]
        )
        acc = _corner(
            acc, planes_ptr, cells, y1, x0, wx0 * wy1, R, mask & (y1 < R)[:, None]
        )
        acc = _corner(
            acc,
            planes_ptr,
            cells,
            y1,
            x1,
            wx1 * wy1,
            R,
            mask & ((x1 < R) & (y1 < R))[:, None],
        )
        return acc

    @triton.jit
    def _sample_fwd(
        planes_ptr,
        pos_ptr,
        out_ptr,
        N,
        C,
        R,
        s_b,
        s_p,
        s_c,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """out[b, c, n] = sum over the three planes of the bilinear lookup of planes[b, p, c] at pos[b, n]."""
        b = tl.program_id(0)
        n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = (n < N)[:, None] & (c < C)[None, :]
        p = pos_ptr + (b * N + n) * 3
        x = tl.load(p, mask=n < N, other=0.0)
        y = tl.load(p + 1, mask=n < N, other=0.0)
        z = tl.load(p + 2, mask=n < N, other=0.0)
        c_off = c[None, :] * s_c + tl.zeros([BLOCK_N, BLOCK_C], dtype=tl.int64)
        base = b * s_b
        # PLANE_AXES ((0, 1), (1, 2), (0, 2)), summed as (plane 0 + plane 1) + plane 2 like the reference
        out = _plane_lookup(planes_ptr, base, x, y, c_off, R, mask, BLOCK_N, BLOCK_C)
        out = out + _plane_lookup(
            planes_ptr, base + s_p, y, z, c_off, R, mask, BLOCK_N, BLOCK_C
        )
        out = out + _plane_lookup(
            planes_ptr, base + 2 * s_p, x, z, c_off, R, mask, BLOCK_N, BLOCK_C
        )
        tl.store(out_ptr + (b * C + c[None, :]) * N + n[:, None], out, mask=mask)

    @triton.jit
    def _segment_sum(
        gout_ptr, point_ptr, weight_ptr, offset_ptr, grad_ptr, C, BLOCK_C: tl.constexpr
    ):
        """grad[cell, cols] = sum over the cell's pairs j of gout[point_j, cols] * weight_j, in order."""
        cell = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        cmask = cols < C
        start = tl.load(offset_ptr + cell)
        end = tl.load(offset_ptr + cell + 1)
        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for j in range(start, end):
            p = tl.load(point_ptr + j)
            w = tl.load(weight_ptr + j) + tl.zeros([BLOCK_C], dtype=tl.float32)
            g = tl.load(gout_ptr + p * C + cols, mask=cmask, other=0.0)
            # Rounded product, then rounded add (no FMA): the bits PyTorch's `gOut * w` atomic add produces.
            prod = tl.inline_asm_elementwise(
                "mul.rn.f32 $0, $1, $2;",
                "=r,r,r",
                [g, w],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
            acc = tl.inline_asm_elementwise(
                "add.rn.f32 $0, $1, $2;",
                "=r,r,r",
                [acc, prod],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        tl.store(grad_ptr + cell * C + cols, acc, mask=cmask)


def sample_planes_fused(planes, pos):
    """sample_planes on the GPU in one launch: planes (B, 3, C, R, R), any batch / plane / channel strides
    with contiguous (R, R); pos (B, N, 3) -> (B, N, C) fp32, a permuted view of a (B, C, N) buffer."""
    B, _, C, R, _ = planes.shape
    N = pos.shape[1]
    assert planes.stride(-1) == 1 and planes.stride(-2) == R
    out = torch.empty(B, C, N, device=planes.device, dtype=torch.float32)
    block_n, block_c = 128, 32
    _sample_fwd[(B, triton.cdiv(N, block_n), triton.cdiv(C, block_c))](
        planes,
        pos.contiguous().float(),
        out,
        N,
        C,
        R,
        planes.stride(0),
        planes.stride(1),
        planes.stride(2),
        BLOCK_N=block_n,
        BLOCK_C=block_c,
        num_warps=8,
    )
    return out.permute(0, 2, 1)


def planes_grad(gout, pos, height, width):
    """d(sum gout * sample_planes) / d planes: gout (B, N, C), pos (B, N, 3) -> (B, 3, C, H, W) float32.

    One segment sum over the 3B planes; pairs whose corner falls outside the plane go to a spare
    trailing cell that is dropped, so no host sync is needed.
    """
    B, N, C = gout.shape
    hw = height * width
    cells, weights = bilinear_corners(plane_grids(pos), height, width)  # (3, B, N, 4)
    plane_offset = (torch.arange(3 * B, device=gout.device) * hw).view(3, B, 1, 1)
    keys = torch.where(
        cells >= 0, cells + plane_offset, torch.full_like(cells, 3 * B * hw)
    )
    point = torch.arange(N, device=gout.device).view(1, 1, N, 1)
    point = point + (torch.arange(B, device=gout.device) * N).view(
        1, B, 1, 1
    )  # gout row
    keys, order = torch.sort(keys.reshape(-1), stable=True)
    points = point.expand(3, B, N, 4).reshape(-1)[order].to(torch.int32)
    weights = weights.reshape(-1)[order].contiguous()
    offsets = torch.zeros(3 * B * hw + 2, device=gout.device, dtype=torch.int32)
    offsets[1:] = torch.bincount(keys, minlength=3 * B * hw + 1).cumsum(0)
    grad = torch.empty(3 * B * hw + 1, C, device=gout.device, dtype=torch.float32)
    block_c = 64
    _segment_sum[(3 * B * hw + 1, triton.cdiv(C, block_c))](
        gout.float().contiguous(),
        points,
        weights,
        offsets,
        grad,
        C,
        BLOCK_C=block_c,
        num_warps=2,
    )
    return grad[:-1].view(3, B, height, width, C).permute(1, 0, 4, 2, 3)


class _TriplaneSample(torch.autograd.Function):
    @staticmethod
    def forward(ctx, planes, pos):
        assert not pos.requires_grad, "the position gradient is not implemented"
        ctx.save_for_backward(pos)
        ctx.shape, ctx.dtype = planes.shape, planes.dtype
        return sample_planes_fused(planes, pos)

    @staticmethod
    def backward(ctx, gout):
        (pos,) = ctx.saved_tensors
        height, width = ctx.shape[-2:]
        return planes_grad(gout, pos, height, width).to(ctx.dtype), None


def sample_triplane_feat(planes, pos):
    """planes (B, 3, C, R, R) at pos (B, N, 3) in [-1, 1] -> (B, N, C); pos carries no gradient."""
    if planes.is_cuda:
        return _TriplaneSample.apply(planes, pos)
    return sample_planes(planes, pos)
