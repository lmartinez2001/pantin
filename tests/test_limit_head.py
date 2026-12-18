"""The limit head: a pooled regression of the two limits (loss.use_limit_head) and its inference read."""

import numpy as np
import torch
import torch.nn as nn

from src.inference.bounds import part_limits_head
from src.losses.barrier import calc_limit_regression_pooled, limits_from_head
from src.model.model_utils import Fp32Sequential

D = 8


def batch(B=2, N=60, parts=3):
    torch.manual_seed(0)
    part = torch.arange(N).repeat(B, 1) % parts  # (B, N) part ids 0..parts-1
    jc = torch.where(
        part == 0, 0, torch.where(part == 1, 1, 2)
    )  # (B, N) fixed, prismatic, revolute
    theta = torch.zeros(B, N, 1)
    lo = (
        torch.where(part == 1, -0.1, -0.2).float().unsqueeze(-1)
    )  # (B, N, 1), constant on a part
    hi = torch.where(part == 1, 0.3, 0.5).float().unsqueeze(-1)
    emb = torch.randn(B, N, D) + part.unsqueeze(-1).float()  # (B, N, D)
    tw = torch.randn(B, N, 6) * 0.1  # (B, N, 6)
    return part, jc, theta, lo, hi, emb, tw


def test_limit_regression_learns_the_two_limits_of_the_moving_parts():
    part, jc, theta, lo, hi, emb, tw = batch()
    head = Fp32Sequential(nn.Linear(D + 6, 32), nn.SiLU(), nn.Linear(32, 2))
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=0.01)
    scale = torch.ones_like(theta)
    first = None
    for _ in range(300):
        loss = calc_limit_regression_pooled(
            head, lo, hi, theta, scale, emb, tw, part, jc, 3
        )
        first = first or float(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss) < 0.05 * first
    labels = part[0].numpy()
    roots, found = part_limits_head(head, emb[0], tw[0], labels, 3)
    assert found.all() and roots.shape == (3, 2)
    assert np.allclose(roots[1], [-0.1, 0.3], atol=0.03) and np.allclose(
        roots[2], [-0.2, 0.5], atol=0.03
    )


def test_the_head_orders_its_limits_and_the_loss_skips_fixed_and_empty_parts():
    part, jc, theta, lo, hi, emb, tw = batch()
    head = Fp32Sequential(nn.Linear(D + 6, 16), nn.SiLU(), nn.Linear(16, 2))
    a, b = limits_from_head(head, torch.randn(5, D), torch.randn(5, 6))
    assert (a <= 0).all() and (b >= 0).all()
    # a padded part count (4 > 3) and wild limits on the fixed part change nothing
    ref = calc_limit_regression_pooled(
        head, lo, hi, theta, torch.ones_like(theta), emb, tw, part, jc, 3
    )
    lo2, hi2 = lo.clone(), hi.clone()
    lo2[part == 0], hi2[part == 0] = -9.0, 9.0
    out = calc_limit_regression_pooled(
        head, lo2, hi2, theta, torch.ones_like(theta), emb, tw, part, jc, 4
    )
    assert torch.allclose(ref, out)
