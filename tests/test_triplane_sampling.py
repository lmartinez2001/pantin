"""sample_triplane_feat: bitwise equality with the pinned reference (forward and
backward), plane order (x, y) / (y, z) / (x, z), non-contiguous channel slices."""

import sys

import pytest
import torch
import torch.nn.functional as F

from src.model.PVCNN.triplane_sample import sample_triplane_feat


def reference_sample_triplane_feat(feature_triplane, normalized_pos):
    """The pinned spec; keep it independent of `sample_triplane_feat`.

    feature_triplane (B, 3, C, R, R); normalized_pos (B, N, 3) in [-1, 1].
    Returns (B, N, C), the sum of the three bilinear plane lookups.
    """
    tri_plane = torch.unbind(feature_triplane, dim=1)

    x_feat = F.grid_sample(
        tri_plane[0],
        torch.cat(
            [normalized_pos[:, :, 0:1], normalized_pos[:, :, 1:2]], dim=-1
        ).unsqueeze(dim=1),
        padding_mode="border",
        align_corners=True,
    )
    y_feat = F.grid_sample(
        tri_plane[1],
        torch.cat(
            [normalized_pos[:, :, 1:2], normalized_pos[:, :, 2:3]], dim=-1
        ).unsqueeze(dim=1),
        padding_mode="border",
        align_corners=True,
    )
    z_feat = F.grid_sample(
        tri_plane[2],
        torch.cat(
            [normalized_pos[:, :, 0:1], normalized_pos[:, :, 2:3]], dim=-1
        ).unsqueeze(dim=1),
        padding_mode="border",
        align_corners=True,
    )
    final_feat = x_feat + y_feat + z_feat
    return final_feat.squeeze(dim=2).permute(0, 2, 1)


def _inputs(batch=2, channels=7, res=16, points=64, seed=0, extra_channels=0):
    """Returns planes (B, 3, C, R, R) and pos (B, N, 3) in [-1.4, 1.4].

    ``extra_channels`` makes the planes a channel slice of a wider stack, i.e. a
    non-contiguous view, as callers pass.
    """
    gen = torch.Generator().manual_seed(seed)
    total = channels + extra_channels
    planes = torch.randn(batch, 3, total, res, res, generator=gen)
    if extra_channels:
        planes = planes[:, :, extra_channels:]
        assert not planes.is_contiguous()
    # Some points outside [-1, 1] so padding_mode='border' is exercised.
    pos = torch.empty(batch, points, 3).uniform_(-1.4, 1.4, generator=gen)
    return planes, pos


def test_forward_is_bitwise_identical():
    """The forward output equals the reference bitwise."""
    planes, pos = _inputs()
    got = sample_triplane_feat(planes, pos)
    want = reference_sample_triplane_feat(planes, pos)
    assert got.shape == want.shape == (planes.shape[0], pos.shape[1], planes.shape[2])
    assert torch.equal(got, want), (got - want).abs().max().item()


def test_forward_identical_on_noncontiguous_channel_slice():
    """A strided channel slice (the real calling pattern) still matches bitwise."""
    planes, pos = _inputs(channels=5, extra_channels=6)
    assert torch.equal(
        sample_triplane_feat(planes, pos), reference_sample_triplane_feat(planes, pos)
    )


def test_backward_is_bitwise_identical():
    """Plane and position gradients equal the reference bitwise."""
    planes, pos = _inputs(seed=3)
    grads = []
    for fn in (sample_triplane_feat, reference_sample_triplane_feat):
        p = planes.clone().requires_grad_(True)
        q = pos.clone().requires_grad_(True)
        # Non-uniform weighting so a wrong plane/coordinate pairing cannot cancel.
        out = fn(p, q)
        (out * torch.linspace(0.1, 2.0, out.shape[-1])).sum().backward()
        grads.append((p.grad, q.grad))
    assert torch.equal(grads[0][0], grads[1][0]), "plane gradients differ"
    assert torch.equal(grads[0][1], grads[1][1]), "position gradients differ"


def test_plane_order_is_xy_yz_xz():
    """Plane i reads coordinate pair i of (x, y), (y, z), (x, z), checked one plane at a time."""
    planes, pos = _inputs(batch=1, channels=3, res=8, points=32, seed=11)
    pairs = ((0, 1), (1, 2), (0, 2))
    for plane_idx, (a, b) in enumerate(pairs):
        masked = torch.zeros_like(planes)
        masked[:, plane_idx] = planes[:, plane_idx]
        got = sample_triplane_feat(masked, pos)
        grid = torch.cat(
            [pos[:, :, a : a + 1], pos[:, :, b : b + 1]], dim=-1
        ).unsqueeze(1)
        want = (
            F.grid_sample(
                planes[:, plane_idx], grid, padding_mode="border", align_corners=True
            )
            .squeeze(2)
            .permute(0, 2, 1)
        )
        assert torch.equal(got, want), f"plane {plane_idx} reads the wrong axes"


def _cuda_or_skip():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")


def _plane_grad(fn, planes, pos, gout):
    p = planes.clone().requires_grad_(True)
    (fn(p, pos) * gout).sum().backward()
    return p.grad


def test_matches_on_cuda():
    """The CUDA forward matches the reference bitwise."""
    _cuda_or_skip()
    planes, pos = _inputs(batch=2, channels=16, res=32, points=512, seed=5)
    planes, pos = planes.cuda(), pos.cuda()
    assert torch.equal(
        sample_triplane_feat(planes, pos), reference_sample_triplane_feat(planes, pos)
    )


def test_cuda_forward_matches_on_channel_slice_bf16_and_exact_corners():
    """The fused CUDA forward is bitwise the reference on a strided channel slice, on bf16 planes under
    autocast (read as fp32, as autocast does) and on points sitting exactly on cell corners and the border."""
    _cuda_or_skip()
    planes, pos = _inputs(
        batch=2, channels=37, res=64, points=2048, seed=7, extra_channels=3
    )
    pos[0, :4] = torch.tensor(
        [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1.0, -1.0, 0.5]]
    )
    pos[0, 4:68] = torch.randint(0, 64, (64, 3)).float() / 63 * 2 - 1
    planes, pos = planes.cuda(), pos.cuda()
    got, want = (
        sample_triplane_feat(planes, pos),
        reference_sample_triplane_feat(planes, pos),
    )
    assert got.stride() == want.stride() and torch.equal(got, want)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        got = sample_triplane_feat(planes.bfloat16(), pos)
        want = reference_sample_triplane_feat(planes.bfloat16(), pos)
    assert got.dtype == want.dtype == torch.float32 and torch.equal(got, want)


def test_cuda_backward_is_deterministic_and_exact():
    """The Triton backward is bitwise reproducible and equals the float64 gradient to float32 rounding;
    PyTorch's atomic backward only agrees to its own reordering noise."""
    _cuda_or_skip()
    planes, pos = _inputs(batch=2, channels=70, res=32, points=4096, seed=5)
    pos[0, :8] = torch.tensor(
        [
            [1.0, 1.0, 1.0],
            [-1.0, -1.0, -1.0],
            [0.0, 1.0, 0.5],
            [1.0, 0.0, -1.0],
            [0.0, 0.0, 0.0],
            [1.3, -1.3, 0.2],
            [2.0, 2.0, 2.0],
            [0.25, -0.5, 1.0],
        ]
    )
    gout = torch.linspace(0.1, 2.0, planes.shape[2]).view(1, 1, -1) * torch.randn(
        2, 4096, 1
    )
    planes_c, pos_c, gout_c = planes.cuda(), pos.cuda(), gout.cuda()
    ours = _plane_grad(sample_triplane_feat, planes_c, pos_c, gout_c)
    again = _plane_grad(sample_triplane_feat, planes_c, pos_c, gout_c)
    assert torch.equal(ours, again), "the Triton backward is not deterministic"
    exact = _plane_grad(
        reference_sample_triplane_feat, planes.double(), pos.double(), gout.double()
    )
    err = (ours.double().cpu() - exact).abs().max().item()
    scale = exact.abs().max().item()
    assert err <= 2e-6 * scale, (
        f"max error {err:.3e} against the float64 gradient (scale {scale:.3e})"
    )
    atomic = _plane_grad(reference_sample_triplane_feat, planes_c, pos_c, gout_c)
    assert torch.allclose(ours, atomic, rtol=1e-5, atol=1e-6 * scale)


def test_cuda_backward_bits_match_pytorch_where_no_sum_occurs():
    """Points whose corner cells do not overlap (plus two at the border): PyTorch writes each cell at
    most twice, so its backward is deterministic there and the bits must match (weights, products, sums)."""
    _cuda_or_skip()
    res, batch, channels = 64, 1, 5
    gen = torch.Generator().manual_seed(9)
    planes = torch.randn(batch, 3, channels, res, res, generator=gen)
    # Cells (row, col) at least 2 apart in both axes, mapped to [-1, 1], plus sub-cell offsets.
    cells = torch.tensor(
        [[3, 3], [3, 20], [20, 3], [20, 20], [40, 40], [60, 10], [10, 60], [63, 63]]
    )
    offs = torch.tensor(
        [
            [0.0, 0.0],
            [0.25, 0.5],
            [0.999, 0.001],
            [0.5, 0.5],
            [0.1, 0.9],
            [0.0, 0.7],
            [0.3, 0.0],
            [0.0, 0.0],
        ]
    )
    xy = (cells + offs) / (res - 1) * 2 - 1  # (8, 2)
    z = (torch.tensor([50, 30, 5, 45, 15, 25, 35, 55]) + offs[:, 1]) / (res - 1) * 2 - 1
    pos = torch.zeros(batch, 8 + 2, 3)
    # planes read (x, y), (y, z), (x, z): every pair of points is at least 2 cells apart on each
    pos[0, :8, 0], pos[0, :8, 1], pos[0, :8, 2] = xy[:, 0], xy[:, 1], z
    pos[0, 8] = torch.tensor([1.7, -1.2, 1.0])  # outside: clamped to the border corner
    pos[0, 9] = torch.tensor([-1.0, -1.0, -1.0])
    gout = torch.randn(batch, 10, channels, generator=gen)
    planes_c, pos_c, gout_c = planes.cuda(), pos.cuda(), gout.cuda()
    ours = _plane_grad(sample_triplane_feat, planes_c, pos_c, gout_c)
    theirs = _plane_grad(reference_sample_triplane_feat, planes_c, pos_c, gout_c)
    assert torch.equal(ours, theirs), (ours - theirs).abs().max().item()


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    sys.exit(1 if failures else 0)
