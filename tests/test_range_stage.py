"""The range stage on the main tree: the barrier-root readout recovers known roots of a synthetic B(u), the
continuous-joint target is one-sided, LoRA trains the adapters and the heads only, and a hot start maps a plain
trunk checkpoint onto the adapted model exactly."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.inference import first_roots, predicted_part_extents
from src.losses.barrier import calc_barrier_loss
from test_model_cpu import batch, build


class Shift(nn.Module):
    """Transport that appends u: z(u) = [z0 | u]; z0 (P, S, 2) carries the part's (lo, hi)."""

    def forward(self, z0, xi, u):
        return torch.cat([z0, u], dim=-1)


class Quadratic(nn.Module):
    """B = (u - lo)(u - hi): negative inside (lo, hi), zero at the limits, positive outside."""

    def forward(self, x):
        lo, hi, u = x[..., 0:1], x[..., 1:2], x[..., 2:3]
        return (u - lo) * (u - hi)


class Constant(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        return torch.full_like(x[..., :1], self.value)


LIMITS = torch.tensor(
    [
        [-0.30, 0.70],  # rest inside
        [0.00, 0.52],  # rest ON the lower limit: the anchor window picks the segment
        [0.40, 1.00],  # limits exclude the observed pose: the nearest negative segment
        [-1.234, 1.567],  # off-grid roots, interpolated
    ]
)  # (P, 2)


def test_first_roots_recover_known_roots():
    lower, upper, found_lo, found_hi = first_roots(Quadratic(), Shift(), LIMITS, torch.zeros(4, 6))  # fmt: skip
    assert found_lo.all() and found_hi.all()
    torch.testing.assert_close(torch.stack([lower, upper], -1), LIMITS, atol=1e-3, rtol=0)  # fmt: skip


def test_first_roots_off_grid_and_rootless_profiles():
    z = torch.tensor(
        [[-5.0, 5.0]]
    )  # the segment covers the whole window: both ends unfound, at the grid edges
    lower, upper, found_lo, found_hi = first_roots(Quadratic(), Shift(), z, torch.zeros(1, 6))  # fmt: skip
    assert not found_lo.any() and not found_hi.any()
    assert lower.item() == pytest.approx(-2.0) and upper.item() == pytest.approx(2.0)
    # a barrier positive everywhere: (0, 0), unfound
    lower, upper, found_lo, found_hi = first_roots(Constant(1.0), Shift(), z, torch.zeros(1, 6))  # fmt: skip
    assert (lower.item(), upper.item()) == (0.0, 0.0) and not (
        found_lo | found_hi
    ).any()


def test_predicted_part_extents_pools_points_and_converts_units():
    # 3 parts of 50 points, each point carrying its part's limits; types fixed, prismatic, revolute
    per_part = torch.tensor([[-0.3, 0.7], [0.0, 0.5], [0.0, 0.25]])
    labels = np.repeat([0, 1, 2], 50)
    out = predicted_part_extents(Quadratic(), Shift(), per_part[labels], np.zeros((150, 6)), labels, [0, 1, 2])  # fmt: skip
    np.testing.assert_allclose(out["roots"], per_part.numpy(), atol=1e-3)
    np.testing.assert_allclose(out["ranges"][:, 1], [0.0, 0.5, 0.25 * np.pi], atol=4e-3)


def test_continuous_joint_gets_the_one_sided_target():
    """A continuous hinge (width 2 flow units) is satisfied by any barrier below -0.25: no zero crossing, no
    distance regression; the same barrier on a bounded hinge is penalized."""
    B, N = 1, 64
    theta = torch.zeros(B, N, 1)
    scale = torch.full((B, N, 1), np.pi)
    jc = torch.full((B, N), 2)
    emb = torch.zeros(B, N, 2)
    args = (Constant(-0.5), Shift(), emb, torch.zeros(B, N, 6), jc)
    cont = calc_barrier_loss(args[0], args[1], -np.pi * torch.ones(B, N, 1), np.pi * torch.ones(B, N, 1), theta, scale, *args[2:])  # fmt: skip
    assert cont[0].item() == 0.0 and cont[1].item() == 0.0
    bounded = calc_barrier_loss(args[0], args[1], torch.zeros(B, N, 1), torch.ones(B, N, 1), theta, scale, *args[2:])  # fmt: skip
    assert bounded[0].item() > 0 and bounded[1].item() > 0


RANGE_STAGE = [
    "loss.use_barrier=true", "lora_rank=4", "lora_lr=3e-4", "lr=1e-4", "loss.use_cross_pose=false",
    "dataset.sample_pair=false", "dataset.pair_correspondence=false", "loss.barrier_num_points=256",
]  # fmt: skip


def test_lora_range_stage_trains_the_adapters_and_the_heads_only():
    model = build(RANGE_STAGE)
    (opt,), _ = model.configure_optimizers()
    lrs = {
        g["name"]: g["initial_lr"] for g in opt.param_groups
    }  # before the warmup factor
    assert lrs == {"twist_head": 1e-4, "feature_head": 1e-4, "transport": 1e-4, "barrier_head": 1e-4, "lora": 3e-4}  # fmt: skip
    assert opt.defaults["weight_decay"] == 0.01
    assert len(model.lora_params) == 6 * 4 * 2
    model.train()
    b = {k: v for k, v in batch().items() if not k.endswith("_pair")}
    loss = model.training_step(b, 0)
    assert torch.isfinite(loss) and {"barrier_bnd", "barrier_int", "barrier_pooled"} <= set(model.loss_weights)  # fmt: skip
    loss.backward()
    assert all(p.grad is None for p in model.pvcnn.parameters())
    assert all(p.grad is None for n, p in model.triplane_transformer.named_parameters() if n.endswith(".original"))  # fmt: skip
    b_grads = [
        p.grad for p in model.lora_params if p.shape[1] == 4
    ]  # B (out, r) starts at zero, gets the gradient
    assert all(g is not None and g.abs().max() > 0 for g in b_grads)


def test_hot_start_maps_a_plain_trunk_onto_lora(tmp_path):
    from train import hot_start

    trunk = build()  # the trunk recipe: no barrier heads, plain transformer weights
    path = tmp_path / "trunk.ckpt"
    torch.save({"state_dict": trunk.state_dict()}, path)
    stage = build(RANGE_STAGE + [f"ckpt_path={path}", "hot_start_skip=transport"])
    model = hot_start(stage.cfg)
    pc = batch()["pc"][:1]
    normals = batch()["normals"][:1]
    trunk.eval(), model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model.encode_planes(pc, normals), trunk.encode_planes(pc, normals))  # fmt: skip
    torch.testing.assert_close(model.twist_head[0].weight, trunk.twist_head[0].weight)


def test_linear_transport_is_a_straight_line_and_trains():
    from src.model.latent_transport import FlowTransport

    t = FlowTransport(latent_dim=8, linear=True)
    z0, xi = torch.randn(5, 8), torch.randn(5, 6)  # (P, D), (P, 6)
    u = torch.linspace(-2, 2, 5)[:, None]  # (P, 1)
    torch.testing.assert_close(t(z0, xi, torch.zeros(5, 1)), z0)
    torch.testing.assert_close(t(z0, xi, 2 * u) - z0, 2 * (t(z0, xi, u) - z0))
    model = build(RANGE_STAGE + ["latent_transport.linear=true"])
    loss = model.training_step(batch(), 0)
    loss.backward()
    assert (
        torch.isfinite(loss) and model.transport.tangent[0].weight.grad.abs().max() > 0
    )
