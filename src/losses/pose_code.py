"""Pose code: a fixed Fourier encoding of the joint state on the last pose_code_dim channels.

One variable x in flow units (theta / joint_scale; 1 = 180 degrees on a hinge, the object scale on a
slide): the travel from the lower stop for a bounded joint, the travel from the URDF rest pose for a
continuous one (no stop, so the rest orientation is the gauge). The bank is the harmonics of the full
turn, w_k = k pi for k = 1..K, K = pose_code_dim / 2, so the code is periodic in one turn (x + 2) and
band 1 is injective on [0, 2), where every bounded joint lives:

    E(x) = [cos(w_k x), sin(w_k x)]_k / sqrt(K),   zero for fixed parts.

Two states of one joint relate by the block rotation R_delta with delta = (theta_A - theta_B) /
joint_scale, which needs no limit: pose_abs anchors the block to E(x) in both poses of a pair,
pose_rel ties the pair by R_delta.
"""

import math

import torch
import torch.nn.functional as F

from src.losses.common import continuous_joint_mask

TURN = 2.0  # one full turn in flow units; the period of the code


def pose_bank(cfg, device, dtype=torch.float32):
    """w_k = k pi, k = 1..K (K,): the harmonics of the turn."""
    K = cfg.pose_code_dim // 2
    return math.pi * torch.arange(1, K + 1, device=device, dtype=dtype)


def pose_state(batch):
    """x (B, N, 1): travel from the lower stop, or from rest where the joint has no stop."""
    continuous = continuous_joint_mask(
        batch["theta_min"], batch["theta_max"], batch["joint_scale"]
    )
    origin = torch.where(
        continuous, torch.zeros_like(batch["theta"]), batch["theta_min"]
    )
    return (batch["theta"] - origin) / batch["joint_scale"]


def pose_code_target(x, joint_class, w):
    """E(x) (B, N, 2K) for x (B, N, 1); zero rows on fixed parts."""
    phase = x * w  # (B, N, K)
    code = torch.cat([phase.cos(), phase.sin()], dim=-1) / math.sqrt(w.numel())
    return code * (joint_class > 0).unsqueeze(-1)


def rotate_pose_code(z, delta, w):
    """R_delta z (B, N, 2K): the code at x + delta from the code z at x."""
    K = w.numel()
    phi = delta * w  # (B, N, K)
    c, s = phi.cos(), phi.sin()
    x, y = z[..., :K], z[..., K:]
    return torch.cat([x * c - y * s, x * s + y * c], dim=-1)


def decode_pose(z, w):
    """x in [0, 2) from band 1's principal angle; z (..., 2K)."""
    K = w.numel()
    return (torch.atan2(z[..., K], z[..., 0]) / w[0]) % TURN


def _circular_error(a, b):
    """|a - b| on the circle of period TURN, in [0, TURN / 2]."""
    return ((a - b + TURN / 2) % TURN - TURN / 2).abs()


def _masked_mean(v, m):
    """Mean of v (B, N) over the points where m (B, N) is True; NaN when there are none."""
    m = m.to(v.dtype)
    return (v * m).sum() / m.sum()


def _masked_pearson(a, b, m):
    """Pearson correlation of a and b (B, N) over the points where m is True."""
    m = m.to(a.dtype)
    n = m.sum()
    a = (a - (a * m).sum() / n) * m
    b = (b - (b * m).sum() / n) * m
    return (a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12)


def calc_pose_code_loss(cfg, feats, batch, feats_pair=None):
    """({pose_abs, pose_rel}, metrics) on the pose block of feats (B, N, C); pose_rel is zero without a pair."""
    w = pose_bank(
        cfg, feats.device, torch.promote_types(feats.dtype, torch.float32)
    )  # never below fp32
    D = cfg.pose_code_dim
    z = feats[..., -D:]  # (B, N, D)
    movable = batch["joint_class"] > 0  # (B, N)
    x = pose_state(batch)  # (B, N, 1)
    target = pose_code_target(x, batch["joint_class"], w)  # (B, N, D)

    loss_abs = ((z - target) ** 2).sum(-1).mean()
    loss_rel = feats.new_zeros(())  # no pair: the term is zero (and logged as such)
    if feats_pair is not None:
        z_pair = feats_pair[..., -D:]
        delta = (batch["theta"] - batch["theta_pair"]) / batch[
            "joint_scale"
        ]  # (B, N, 1)
        target_pair = rotate_pose_code(target, -delta, w)
        loss_abs = 0.5 * (loss_abs + ((z_pair - target_pair) ** 2).sum(-1).mean())
        z_pair_rot = rotate_pose_code(z_pair, delta, w)  # (B, N, D)
        loss_rel = ((z - z_pair_rot) ** 2).sum(-1).mean()

    with torch.no_grad():
        zn = F.normalize(z, dim=-1)
        metrics = {
            "pose_norm": _masked_mean(z.norm(dim=-1), movable),
            "pose_fixed_norm": _masked_mean(z.norm(dim=-1), ~movable),
            "pose_abs_cos": _masked_mean((zn * target).sum(-1), movable),
            "pose_x_mae": _masked_mean(
                _circular_error(decode_pose(zn, w), x[..., 0]), movable
            ),  # fmt: skip
        }
        if feats_pair is not None:
            # rotation-law residual relative to the code's energy, and whether the code
            # moves with the pose difference: Pearson(||z_A - z_B|| on unit codes, |delta|)
            resid = (z - z_pair_rot).pow(2).sum(-1)
            metrics["pose_rel_err"] = _masked_mean(resid, movable) / _masked_mean(z.pow(2).sum(-1), movable).clamp_min(1e-12)  # fmt: skip
            dist = (zn - F.normalize(z_pair, dim=-1)).norm(dim=-1)
            metrics["pose_dist_corr"] = _masked_pearson(dist, delta[..., 0].abs(), movable)  # fmt: skip
    return {"pose_abs": loss_abs, "pose_rel": loss_rel}, metrics
