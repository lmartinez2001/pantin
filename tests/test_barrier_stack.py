"""The barrier loss evaluates every offset in one transport call: same losses and gradients as one call per offset."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses.barrier import _barrier_sdf_loss
from src.model.latent_transport import FlowTransport
from src.model.model_utils import Fp32Sequential

D = 16


def per_offset(head, transport, lo, hi, movable, unbounded, emb, xi, extra=None):
    """The loss as shipped until 2026-11-13: one transport and one head call per offset. Shapes as _barrier_sdf_loss."""
    mean = lambda v, m: (
        torch.where(m, v, torch.zeros_like(v)).sum()
        / m.to(v.dtype).sum().clamp_min(1.0)
    )
    at = lambda o: head(transport(emb, xi, o)) + (0 if extra is None else extra(o))
    bnd = mean(at(lo) ** 2 + at(hi) ** 2, movable & ~unbounded)
    offsets = [lo + torch.rand_like(lo) * (hi - lo) for _ in range(2)]
    for _ in range(2):
        u = torch.rand_like(lo) * 0.5
        offsets.append(torch.where(torch.rand_like(lo) < 0.5, hi + u, lo - u))
    offsets = [torch.zeros_like(lo)] + [
        torch.where(unbounded, (2 * torch.rand_like(o) - 1) * 2.0, o) for o in offsets
    ]
    sdf = 0.0
    for o in offsets:
        b = at(o)
        sdf = sdf + mean(
            torch.where(unbounded, F.relu(b + 0.25), b - torch.maximum(lo - o, o - hi))
            ** 2,
            movable,
        )
    return bnd, sdf / len(offsets)


def test_stacked_offsets_match_one_call_per_offset():
    torch.manual_seed(0)
    transport = FlowTransport(
        latent_dim=D, hidden_dim=32, n_steps=8, velocity_bound=10.0
    )
    head = Fp32Sequential(nn.Linear(D, 8), nn.ReLU(), nn.Linear(8, 1))
    geo = nn.Linear(1, 1)
    emb = torch.randn(2, 64, D, requires_grad=True)  # (B, N, D)
    xi = (0.3 * torch.randn(2, 64, 6)).requires_grad_(True)  # (B, N, 6)
    lo, hi = -torch.rand(2, 64, 1), torch.rand(2, 64, 1)  # (B, N, 1)
    movable = torch.rand(2, 64, 1) < 0.5
    unbounded = (torch.rand(2, 64, 1) < 0.1) & movable
    params = [*transport.parameters(), *head.parameters(), *geo.parameters(), emb, xi]
    for extra in (None, lambda o: geo(o.float())):
        out = []
        for fn in (
            lambda: per_offset(
                head, transport, lo, hi, movable, unbounded, emb, xi, extra
            ),
            lambda: _barrier_sdf_loss(
                head,
                transport,
                lo,
                hi,
                movable,
                unbounded,
                emb,
                xi,
                2,
                2,
                0.5,
                extra=extra,
            ),
        ):
            torch.manual_seed(1)  # the same offsets
            bnd, sdf = fn()
            grads = torch.autograd.grad(bnd + sdf, params, allow_unused=True)
            out.append((bnd, sdf, grads))
        (b0, s0, g0), (b1, s1, g1) = out
        assert torch.allclose(b0, b1, rtol=1e-5) and torch.allclose(s0, s1, rtol=1e-5)
        for a, b in zip(g0, g1):
            assert (a is None) == (b is None)
            if a is not None:
                assert torch.allclose(a, b, rtol=1e-3, atol=1e-6)
