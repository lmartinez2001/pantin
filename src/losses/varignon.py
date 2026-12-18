"""Varignon residual: rigidity of the predicted screw field (validation metric, never backpropagated)."""

import torch

from src.screw import moment_at_points


def calc_varignon_residual(twists, points, part_ids):
    """Distance of the predicted screw field from a rigid one; 0 = exactly rigid.

    twists (B, N, 6) origin-reduced (omega | v); points (B, N, 3) in the same normalized frame;
    part_ids (B, N), >= 0 valid. Returns a scalar.
    """
    return _varignon_residual_moment(moment_at_points(twists, points), points, part_ids)


def _varignon_residual_moment(twists_moment, points, part_ids):
    """Per random same-part pair, r_AB = m(B) - m(A) - omega_bar ^ (B - A), omega_bar = (om_A + om_B) / 2.

    Requires point-reduced screws: on origin-reduced twists it would demand
    -omega ^ (B - A) = 0. Pairs come from one random permutation of the point
    axis; cross-part, invalid and self pairs are masked out.
    """
    B, N, _ = twists_moment.shape
    part_ids = part_ids.to(device=twists_moment.device, dtype=torch.long)
    perm = torch.randperm(N, device=twists_moment.device)

    same_part = part_ids == part_ids[:, perm]
    valid = same_part & (part_ids >= 0) & (part_ids[:, perm] >= 0)
    valid = valid & (perm != torch.arange(N, device=twists_moment.device)).unsqueeze(0)

    omega_a = twists_moment[..., :3]
    m_a = twists_moment[..., 3:]
    omega_b = omega_a[:, perm]
    m_b = m_a[:, perm]
    x_a = points
    x_b = points[:, perm]

    omega_bar = 0.5 * (omega_a + omega_b)
    residual = m_b - m_a - torch.cross(omega_bar, x_b - x_a, dim=-1)  # (B, N, 3)
    per_pair = residual.pow(2).mean(dim=-1)
    valid_f = valid.to(per_pair.dtype)
    return (per_pair * valid_f).sum() / valid_f.sum().clamp(min=1.0)
