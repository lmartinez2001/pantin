"""Barrier (joint-limit SDF) supervision: per-point and part-pooled.

Offsets are the normalized flow coordinate u = (theta' - theta_0) / s_k.
None of the losses early-returns: the barrier_head/transport subgraph must run
on every DDP rank or the all-reduce deadlocks.
"""

import torch
import torch.nn.functional as F

from src.contact import contact_at, contact_state, object_groups
from src.losses.common import (
    _movable_point_mask,
    _normalized_interval,
    _pool_mean_by_group,
    unbounded_mask,
)
from src.model.model_utils import limits_from_head


def _barrier_sdf_loss(
    barrier_head,
    transport,
    theta_lo,
    theta_hi,
    movable,
    unbounded,
    embeddings,
    twists,
    n_interior_samples,
    n_exterior_samples,
    exterior_extent,
    window=2.0,
    unbounded_margin=0.25,
    extra=None,
):
    """Target at offset u is d(u) = max(theta_lo - u, u - theta_hi): negative inside, zero at the limits.

    theta_lo, theta_hi, movable, unbounded (..., 1); embeddings (..., D); twists (..., 6). A continuous joint
    (`unbounded`) has no limit: no zero crossing, and the one-sided target B <= -unbounded_margin at u = 0 and at
    uniform offsets over the inference window [-window, window], so "no root" is the learned answer.
    Returns (loss_bnd, loss_sdf): the residual at the two limits and the distance regression at the observed,
    random interior and exterior offsets. `extra(offset)` (..., 1), when given, is added to the barrier.
    """
    bounded = movable & ~unbounded

    def masked_mean(values, mask):
        values = torch.where(mask, values, torch.zeros_like(values))
        return values.sum() / mask.to(values.dtype).sum().clamp_min(1.0)

    def signed_distance(offset):
        return torch.maximum(theta_lo - offset, offset - theta_hi)

    offsets = []
    for _ in range(n_interior_samples):
        u = torch.rand_like(theta_lo)
        offsets.append(theta_lo + u * (theta_hi - theta_lo))
    for _ in range(n_exterior_samples):
        u = torch.rand_like(theta_lo) * exterior_extent
        side = torch.rand_like(theta_lo) < 0.5
        offsets.append(torch.where(side, theta_hi + u, theta_lo - u))
    # unbounded parts: the same number of offsets, uniform over the window
    offsets = [torch.zeros_like(theta_lo)] + [
        torch.where(unbounded, (2 * torch.rand_like(o) - 1) * window, o)
        for o in offsets
    ]
    offsets = [o.detach() for o in offsets]

    # Stack all offsets (two limits + sampled offsets) into a single batched transport and head call.
    stacked = torch.stack([theta_lo, theta_hi] + offsets)  # (K, ..., 1)
    K = stacked.shape[0]
    b = barrier_head(
        transport(
            embeddings.expand(K, *embeddings.shape),
            twists.expand(K, *twists.shape),
            stacked,
        )
    )  # (K, ..., 1)
    if extra is not None:
        b = b + torch.stack([extra(o) for o in stacked.unbind(0)])

    loss_bnd = masked_mean(b[0] ** 2 + b[1] ** 2, bounded)
    loss_sdf = embeddings.new_zeros(())
    for k, offset in enumerate(offsets):
        residual = torch.where(
            unbounded,
            F.relu(b[2 + k] + unbounded_margin),
            b[2 + k] - signed_distance(offset).detach(),
        )
        loss_sdf = loss_sdf + masked_mean(residual**2, movable)
    loss_sdf = loss_sdf / float(len(offsets))

    return loss_bnd, loss_sdf


def calc_barrier_loss(
    barrier_head,
    transport,
    theta_min_abs,
    theta_max_abs,
    theta,
    joint_scale,
    embeddings,
    twists,
    joint_class,
    n_interior_samples=2,
    n_exterior_samples=2,
    exterior_extent=0.5,
):
    """Per-point barrier supervision -> (loss_bnd, loss_sdf) scalars.

    theta_min_abs, theta_max_abs, theta, joint_scale (B, N, 1); embeddings
    (B, N, D); twists (B, N, 6); joint_class (B, N).
    """
    theta_lo, theta_hi = _normalized_interval(
        theta_min_abs, theta_max_abs, theta, joint_scale
    )
    return _barrier_sdf_loss(
        barrier_head,
        transport,
        theta_lo,
        theta_hi,
        _movable_point_mask(joint_class, embeddings),
        unbounded_mask(theta_lo, theta_hi, joint_class),
        embeddings,
        twists,
        n_interior_samples,
        n_exterior_samples,
        exterior_extent,
    )


def _pool_part_targets(
    theta_min_abs: torch.Tensor,
    theta_max_abs: torch.Tensor,
    theta: torch.Tensor,
    joint_scale: torch.Tensor,
    embeddings: torch.Tensor,
    twists: torch.Tensor,
    part_ids: torch.Tensor,
    joint_class: torch.Tensor,
    n_parts: int,
):
    """Pool embeddings, twists, normalized intervals, and joint classes by `(batch, part_id)`."""
    batch_size = embeddings.shape[0]
    device = embeddings.device
    part_ids = part_ids.to(device=device, dtype=torch.long)
    batch_offsets = (
        torch.arange(batch_size, device=device).view(batch_size, 1) * n_parts
    )
    group_ids = (part_ids + batch_offsets).reshape(-1)
    n_groups = batch_size * n_parts

    theta_lo, theta_hi = _normalized_interval(
        theta_min_abs, theta_max_abs, theta, joint_scale
    )
    pooled_embeddings, counts = _pool_mean_by_group(embeddings, group_ids, n_groups)
    pooled_twists, _ = _pool_mean_by_group(twists, group_ids, n_groups)
    pooled_lo, _ = _pool_mean_by_group(theta_lo, group_ids, n_groups)
    pooled_hi, _ = _pool_mean_by_group(theta_hi, group_ids, n_groups)

    # Intervals and joint classes are constant within a part, so group means are exact.
    jc = joint_class.to(device=device, dtype=embeddings.dtype).unsqueeze(-1)
    pooled_jc = (
        _pool_mean_by_group(jc, group_ids, n_groups)[0].round().squeeze(-1).long()
    )
    movable = (counts > 0).unsqueeze(-1) & _movable_point_mask(pooled_jc, embeddings)
    return (
        part_ids,
        pooled_embeddings,
        pooled_twists,
        pooled_lo,
        pooled_hi,
        pooled_jc,
        movable,
    )


def calc_barrier_loss_pooled(
    barrier_head,
    transport,
    theta_min_abs,
    theta_max_abs,
    theta,
    joint_scale,
    embeddings,
    twists,
    part_ids,
    joint_class,
    n_parts,
    n_interior_samples=2,
    n_exterior_samples=2,
    exterior_extent=0.5,
    geometry=None,
):
    """Barrier supervision on part-mean embeddings, matching the statistic queried at inference."""
    (
        part_ids,
        pooled_embeddings,
        pooled_twists,
        pooled_lo,
        pooled_hi,
        pooled_jc,
        movable,
    ) = _pool_part_targets(
        theta_min_abs,
        theta_max_abs,
        theta,
        joint_scale,
        embeddings,
        twists,
        part_ids,
        joint_class,
        n_parts,
    )
    extra = None
    if geometry is not None:
        geo_head, pc, normals = geometry
        state = contact_state(
            *object_groups(pc, normals, part_ids, n_parts), pooled_twists
        )
        extra = lambda offset: geo_head(
            torch.cat([contact_at(state, offset)[:, 0], offset.float()], dim=-1)
        )  # (G, 1)  # noqa: E731
    return _barrier_sdf_loss(
        barrier_head,
        transport,
        pooled_lo,
        pooled_hi,
        movable,
        unbounded_mask(pooled_lo, pooled_hi, pooled_jc),
        pooled_embeddings,
        pooled_twists,
        n_interior_samples,
        n_exterior_samples,
        exterior_extent,
        extra=extra,
    )


def calc_limit_regression_pooled(
    limit_head,
    theta_min_abs,
    theta_max_abs,
    theta,
    joint_scale,
    embeddings,
    twists,
    part_ids,
    joint_class,
    n_parts,
    beta=0.05,
):
    """Smooth-L1 regression of part-level flow-unit limits over movable bounded parts."""
    (
        _,
        pooled_embeddings,
        pooled_twists,
        pooled_lo,
        pooled_hi,
        pooled_jc,
        movable,
    ) = _pool_part_targets(
        theta_min_abs,
        theta_max_abs,
        theta,
        joint_scale,
        embeddings,
        twists,
        part_ids,
        joint_class,
        n_parts,
    )
    mask = movable & ~unbounded_mask(pooled_lo, pooled_hi, pooled_jc)  # (G, 1)
    lo, hi = limits_from_head(limit_head, pooled_embeddings, pooled_twists)
    err = F.smooth_l1_loss(
        lo, pooled_lo.detach(), beta=beta, reduction="none"
    ) + F.smooth_l1_loss(hi, pooled_hi.detach(), beta=beta, reduction="none")  # (G, 1)
    err = torch.where(mask, err, torch.zeros_like(err))
    return err.sum() / mask.to(err.dtype).sum().clamp_min(1.0)
