"""The pose code: unit-norm target, periodic in one turn, exact rotation law, decodable, continuous joints
anchored to rest, zero loss at the target and positive off it."""

import math
from types import SimpleNamespace

import pytest
import torch

from src.losses.pose_code import (
    TURN,
    calc_pose_code_loss,
    decode_pose,
    pose_bank,
    pose_code_target,
    pose_state,
    rotate_pose_code,
)

CFG = SimpleNamespace(pose_code_dim=32)


def _batch(B=2, N=64, seed=0, continuous_every=4):
    """Bounded joints with travel inside one turn; every `continuous_every`-th point a continuous one
    (stand-in limits (-pi, pi), hinge scale pi). Double precision keeps the top band exact."""
    g = torch.Generator().manual_seed(seed)
    rand = lambda: torch.rand(B, N, 1, generator=g, dtype=torch.float64)
    joint_scale = torch.where(
        rand() < 0.5, math.pi, 0.7 * torch.ones(B, N, 1, dtype=torch.float64)
    )
    theta_min = -rand() * joint_scale
    theta_max = theta_min + rand() * 1.8 * joint_scale  # width < one turn
    continuous = torch.zeros(B, N, 1, dtype=torch.bool)
    continuous[:, ::continuous_every] = True
    joint_scale = torch.where(continuous, math.pi, joint_scale)
    theta_min = torch.where(continuous, -math.pi, theta_min)
    theta_max = torch.where(continuous, math.pi, theta_max)
    theta = theta_min + (theta_max - theta_min) * rand()
    theta_pair = theta_min + (theta_max - theta_min) * rand()
    joint_class = torch.randint(0, 3, (B, N), generator=g)
    joint_class[:, ::continuous_every] = 1
    return dict(
        theta=theta,
        theta_pair=theta_pair,
        theta_min=theta_min,
        theta_max=theta_max,
        joint_scale=joint_scale,
        joint_class=joint_class,
        continuous=continuous,
    )


def test_bank_is_the_harmonics_of_the_turn():
    w = pose_bank(CFG, "cpu", torch.float64)
    assert w.numel() == 16
    assert torch.allclose(w, math.pi * torch.arange(1, 17, dtype=w.dtype))


def test_target_unit_norm_zero_for_fixed_and_periodic():
    b = _batch()
    w = pose_bank(CFG, "cpu", torch.float64)
    x = pose_state(b)
    pe = pose_code_target(x, b["joint_class"], w)
    n = pe.norm(dim=-1)
    assert torch.allclose(
        n[b["joint_class"] > 0], torch.ones((), dtype=n.dtype), atol=1e-9
    )
    assert torch.all(n[b["joint_class"] == 0] == 0)
    assert torch.allclose(
        pe, pose_code_target(x + TURN, b["joint_class"], w), atol=1e-9
    )


def test_state_is_travel_from_the_stop_or_from_rest():
    b = _batch()
    x = pose_state(b)
    bounded = ~b["continuous"]
    expect = (b["theta"] - b["theta_min"]) / b["joint_scale"]
    assert torch.allclose(x[bounded], expect[bounded])
    assert torch.allclose(
        x[b["continuous"]], (b["theta"] / b["joint_scale"])[b["continuous"]]
    )
    assert torch.all(x[bounded] >= 0) and torch.all(x[bounded] < TURN)


def test_relative_rotation_law_is_exact():
    b = _batch(seed=1)
    w = pose_bank(CFG, "cpu", torch.float64)
    pe_a = pose_code_target(pose_state(b), b["joint_class"], w)
    pe_b = pose_code_target(
        pose_state({**b, "theta": b["theta_pair"]}), b["joint_class"], w
    )
    delta = (b["theta"] - b["theta_pair"]) / b["joint_scale"]
    assert torch.allclose(pe_a, rotate_pose_code(pe_b, delta, w), atol=1e-9)
    # composing two rotations is one rotation by the sum; any number of turns is fine
    assert torch.allclose(
        rotate_pose_code(rotate_pose_code(pe_b, delta, w), 3 * TURN, w),
        pe_a,
        atol=1e-9,
    )


def test_decode_recovers_the_state():
    b = _batch(seed=2)
    w = pose_bank(CFG, "cpu", torch.float64)
    x = pose_state(b)
    pe = pose_code_target(x, b["joint_class"], w)
    movable = b["joint_class"] > 0
    assert torch.allclose(
        decode_pose(pe, w)[movable], (x[..., 0] % TURN)[movable], atol=1e-9
    )


def test_loss_zero_at_target_and_positive_off_it():
    b = _batch(seed=3)
    w = pose_bank(CFG, "cpu", torch.float64)
    D = CFG.pose_code_dim
    pe_a = pose_code_target(pose_state(b), b["joint_class"], w)
    pe_b = pose_code_target(
        pose_state({**b, "theta": b["theta_pair"]}), b["joint_class"], w
    )
    pad = torch.randn(*pe_a.shape[:-1], 448 - D, dtype=torch.float64)
    feats_a = torch.cat([pad, pe_a], dim=-1)
    feats_b = torch.cat([pad, pe_b], dim=-1)
    losses, metrics = calc_pose_code_loss(CFG, feats_a, b, feats_b)
    assert losses["pose_abs"].item() == pytest.approx(0.0, abs=1e-12)
    assert losses["pose_rel"].item() == pytest.approx(0.0, abs=1e-12)
    assert metrics["pose_abs_cos"].item() == pytest.approx(1.0)
    assert metrics["pose_x_mae"].item() == pytest.approx(0.0, abs=1e-9)
    assert metrics["pose_rel_err"].item() == pytest.approx(0.0, abs=1e-12)
    assert metrics["pose_fixed_norm"].item() == pytest.approx(0.0)
    off, _ = calc_pose_code_loss(CFG, feats_a + 0.1, b, feats_b)
    assert off["pose_abs"].item() > 0
    off, _ = calc_pose_code_loss(CFG, feats_a, b, feats_b + 0.1)
    assert off["pose_rel"].item() > 0


def test_loss_without_a_pair_has_no_relative_term():
    b = _batch(seed=4)
    feats = torch.randn(2, 64, 448, dtype=torch.float64)
    losses, metrics = calc_pose_code_loss(CFG, feats, b)
    assert losses["pose_rel"].item() == 0.0 and "pose_rel_err" not in metrics
    assert losses["pose_abs"].item() > 0
