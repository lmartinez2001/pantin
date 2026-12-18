"""Twist regression loss."""

import torch
import torch.nn.functional as F

TWIST_LOSSES = ("l2", "l1", "smooth_l1")


def part_balance_weights(part_ids, n_parts, alpha):
    """(B, N) point weights n_part^-alpha, mean 1 per cloud: alpha 0 = every point counts the same, alpha 1 = every
    part counts the same (a part of 0.2 % of the points weighs as much as the casing). part_ids (B, N), < 0 = no part
    (they form one group)."""
    ids = part_ids.long()
    ids = torch.where(ids < 0, torch.full_like(ids, n_parts), ids)  # (B, N)
    counts = torch.zeros(ids.shape[0], n_parts + 1, device=ids.device).scatter_add_(
        1, ids, torch.ones(ids.shape, device=ids.device)
    )  # (B, P + 1)
    w = counts.gather(1, ids).pow(-alpha)  # (B, N)
    return w / w.mean(dim=1, keepdim=True)


def calc_twist_loss(
    predicted_twists, target_twists, loss_type="l2", beta=0.1, weights=None
):
    """Twist regression loss: "l2" | "l1" | "smooth_l1" (quadratic below beta) on (B, N, 6) twists; weights (B, N)
    of mean 1 reweigh the points (part_balance_weights), None = the plain mean."""
    if loss_type == "l2":
        per_point = (predicted_twists - target_twists).pow(2)
    elif loss_type == "l1":
        per_point = (predicted_twists - target_twists).abs()
    elif loss_type == "smooth_l1":
        per_point = F.smooth_l1_loss(
            predicted_twists, target_twists, beta=beta, reduction="none"
        )
    else:
        raise ValueError(f"Unknown twist loss_type {loss_type!r}")

    if weights is None:
        return per_point.mean()
    return (per_point.mean(dim=-1) * weights).mean()
