"""Shared loss helpers for movable-joint masks, scatter pooling, and normalized limit intervals."""

from __future__ import annotations

import torch

from src.joints import CONTINUOUS_WIDTH, JOINT_FIXED, JOINT_REVOLUTE


def continuous_joint_mask(theta_min, theta_max, joint_scale):
    """(B, N, 1) bool, True where the joint turns without a stop."""
    return (theta_max - theta_min) / joint_scale > CONTINUOUS_WIDTH


def unbounded_mask(theta_lo, theta_hi, joint_class):
    """(..., 1) bool: a revolute joint whose flow-unit interval theta_lo, theta_hi (..., 1) has the continuous
    stand-in width; joint_class (...)."""
    jc = joint_class.to(device=theta_lo.device, dtype=torch.long).unsqueeze(-1)
    return (jc == JOINT_REVOLUTE) & ((theta_hi - theta_lo) > CONTINUOUS_WIDTH)


def _movable_point_mask(joint_class, reference):
    """(B, N, 1) bool, True where the point's joint moves; `reference` supplies the device."""
    jc = joint_class.to(device=reference.device, dtype=torch.long)
    return (jc != JOINT_FIXED).unsqueeze(-1)


def _pool_mean_by_group(values, group_ids, n_groups):
    """Scatter-mean of values (B, N, D) by group_ids (B*N,) -> (means (G, D), counts (G,))."""
    flat = values.reshape(-1, values.shape[-1])
    sums = flat.new_zeros((n_groups, flat.shape[-1]))
    sums.index_add_(0, group_ids, flat)
    counts = flat.new_zeros((n_groups,))
    counts.scatter_add_(0, group_ids, torch.ones_like(group_ids, dtype=flat.dtype))
    return sums / counts.clamp_min(1.0).unsqueeze(-1), counts


def _normalized_interval(theta_min_abs, theta_max_abs, theta, joint_scale):
    """Joint limits as flow-coordinate offsets (theta' - theta_0) / s_k from the pose; all (B, N, 1)."""
    theta_lo = (theta_min_abs - theta) / joint_scale
    theta_hi = (theta_max_abs - theta) / joint_scale
    return theta_lo, theta_hi
