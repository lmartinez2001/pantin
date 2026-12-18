"""The part-balance weights of the twist loss (loss.twist_part_balance)."""

import torch

from src.losses.twist import calc_twist_loss, part_balance_weights


def _cloud():
    ids = torch.tensor(
        [[0] * 90 + [1] * 9 + [2] * 1, [0] * 50 + [1] * 50]
    ).long()  # (2, 100)
    return ids, 3


def test_weights_have_mean_one_and_alpha_one_gives_every_part_the_same_total():
    ids, P = _cloud()
    w = part_balance_weights(ids, P, 1.0)  # (2, 100)
    assert torch.allclose(w.mean(dim=1), torch.ones(2))
    totals = torch.stack([w[0][ids[0] == k].sum() for k in range(3)])
    assert torch.allclose(totals, totals[0].expand(3))
    assert torch.allclose(
        w[1], torch.ones(100)
    )  # two equal parts: nothing to rebalance


def test_alpha_half_sits_between_the_point_mean_and_the_part_mean():
    ids, P = _cloud()
    w = part_balance_weights(ids, P, 0.5)
    share = (
        w[0][ids[0] == 2].sum() / w[0].sum()
    )  # the one-point part's share of the loss
    assert 0.01 < share < 1.0 / 3.0


def test_loss_with_weights_follows_the_small_part():
    ids, P = _cloud()
    target = torch.zeros(2, 100, 6)
    pred = torch.zeros(2, 100, 6)
    pred[0, 99] = 1.0  # only the one-point part is wrong
    plain = calc_twist_loss(pred, target, "l2")
    balanced = calc_twist_loss(
        pred, target, "l2", weights=part_balance_weights(ids, P, 1.0)
    )
    assert torch.isclose(plain, torch.tensor(1.0 / 200))
    assert torch.isclose(
        balanced, torch.tensor(1.0 / 6)
    )  # a third of cloud 0, averaged with cloud 1's zero
    uniform = torch.ones(2, 100, 6)
    assert torch.isclose(
        calc_twist_loss(
            uniform, target, "smooth_l1", weights=part_balance_weights(ids, P, 1.0)
        ),
        calc_twist_loss(uniform, target, "smooth_l1"),
    )


def test_points_without_a_part_form_their_own_group():
    ids = torch.tensor([[-1] * 10 + [0] * 10]).long()
    w = part_balance_weights(ids, 1, 1.0)
    assert torch.allclose(w, torch.ones(1, 20))
