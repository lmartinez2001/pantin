"""calc_triplet_loss / hierarchical_infonce against the per-feature formulation they replaced."""

import torch
import torch.nn.functional as F

from src.losses.cosine_gather import cosine_at_dense
from src.losses.contrastive import (
    _rows,
    _unit_rows,
    calc_triplet_loss,
    hierarchical_infonce,
)


class _Cfg:
    n_neg_random = 8
    n_neg_hard_pc = 8
    n_neg_feat_pc = 8
    n_neg_adj_pc = 8
    n_neg_feat_topk = False
    pose_code_dim = 4

    class loss:
        hierarchical_infonce_alpha = 0.2
        use_pose_code = False


def reference(featA, featB, featC, anchor_part, neg_part, kin, logit_scale, alpha):
    """The old formulation: cosines from gathered feature tensors (B, M, 1, C) / (B, M, K, C)."""
    B, M, K = neg_part.shape
    b = torch.arange(B).view(B, 1, 1).expand(B, M, K)
    tree = kin[b, anchor_part.unsqueeze(-1).expand(B, M, K), neg_part].float()
    delta = alpha * (tree - 1.0).clamp_min(0.0)
    raw_ab = F.cosine_similarity(featA, featB, dim=-1)
    raw_ac = F.cosine_similarity(featA, featC, dim=-1)
    raw_bc = F.cosine_similarity(featB, featC, dim=-1)
    s_ab = torch.exp(raw_ab * logit_scale)
    s_ac = torch.exp((raw_ac + delta) * logit_scale)
    s_bc = torch.exp((raw_bc + delta) * logit_scale)
    numer = s_ab.squeeze(-1)
    loss = -0.5 * (
        torch.log(numer / (numer + s_ac.sum(-1)))
        + torch.log(numer / (numer + s_bc.sum(-1)))
    )
    acc = ((s_ab > s_ac) & (s_ab > s_bc)).float().mean(-1).mean()
    closest = torch.maximum(s_ac.max(-1)[0], s_bc.max(-1)[0])
    acc_closest = (numer > closest).float().mean()
    x = tree.reshape(-1) - tree.mean()
    y = raw_ac.detach().reshape(-1) - raw_ac.detach().mean()
    hier = -(x * y).sum() / (x.norm() * y.norm())
    return loss.mean(), acc, acc_closest, hier


def _problem(seed=0, B=2, N=300, M=40, K=24, C=16, L=5):
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(B, N, C, generator=g)
    part = torch.randint(0, L, (B, N), generator=g)
    anchor = torch.randint(0, N, (B, M), generator=g)
    pos = torch.randint(0, N, (B, M), generator=g)
    neg = torch.randint(0, N, (B, M, K), generator=g)
    kin = torch.randint(0, 4, (B, L, L), generator=g).float()
    return feats, part, anchor, pos, neg, kin


def test_hierarchical_infonce_matches_the_per_feature_formulation():
    feats, part, anchor, pos, neg, kin = _problem()
    B, M, K = neg.shape
    for alpha in (0.0, 0.2):
        f_new = feats.clone().requires_grad_(True)
        unit = _unit_rows(f_new)
        cos_a = cosine_at_dense_cloud(_rows(unit, anchor), unit)
        cos_b = cosine_at_dense_cloud(_rows(unit, pos), unit)
        b = torch.arange(B).view(B, 1, 1)
        tree = kin[
            b,
            part.gather(1, anchor).unsqueeze(-1),
            part.gather(1, neg.reshape(B, -1)).view(B, M, K),
        ]
        out_new = hierarchical_infonce(
            cos_a.gather(2, pos.unsqueeze(-1)).squeeze(-1),
            cos_a.gather(2, neg),
            cos_b.gather(2, neg),
            tree,
            2.5,
            alpha,
        )
        out_new[0].backward()

        f_ref = feats.clone().requires_grad_(True)
        featA = _rows(f_ref, anchor).unsqueeze(2)
        featB = _rows(f_ref, pos).unsqueeze(2)
        featC = _rows(f_ref, neg.reshape(B, -1)).view(B, M, K, -1)
        out_ref = reference(
            featA,
            featB,
            featC,
            part.gather(1, anchor),
            part.gather(1, neg.reshape(B, -1)).view(B, M, K),
            kin,
            2.5,
            alpha,
        )
        out_ref[0].backward()

        for a, r in zip(out_new, out_ref):
            assert torch.allclose(a, r, atol=1e-5, rtol=1e-5), (a, r)
        assert torch.allclose(f_new.grad, f_ref.grad, atol=1e-5, rtol=1e-4)


def test_calc_triplet_loss_mixes_all_four_strategies():
    torch.manual_seed(0)
    feats, part, anchor, _, neg, kin = _problem(N=200, M=16, K=30)
    kin = torch.ones_like(
        kin
    )  # every part adjacent: the tree-adjacent draw has candidates
    B, N, C = feats.shape
    pc = torch.rand(B, N, 3) * 2 - 1
    pos = torch.randint(0, N, (B, anchor.shape[1], 1))
    feats.requires_grad_(True)
    loss, acc, acc_closest, hier = calc_triplet_loss(
        _Cfg, 1.0, feats, pc, part, anchor, pos, neg, kin
    )
    assert torch.isfinite(loss) and 0.0 <= acc <= 1.0 and 0.0 <= acc_closest <= 1.0
    assert torch.isfinite(hier)
    loss.backward()
    assert feats.grad.abs().sum() > 0


def cosine_at_dense_cloud(rows, cloud):
    """Every cosine of rows (B, M, C) against cloud (B, N, C), through the dense reference."""
    N = cloud.shape[1]
    cols = torch.arange(N).view(1, 1, N).expand(rows.shape[0], rows.shape[1], N)
    return cosine_at_dense(rows, cloud, cols)
