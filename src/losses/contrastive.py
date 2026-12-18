"""Negative mining plus the hierarchical InfoNCE head; alpha = 0 is plain symmetric InfoNCE.

Anchors, positives and negatives are rows of the point cloud, so every cosine is an entry of an
anchor-versus-cloud product; `cosine_at` computes only the entries read, bitwise equal to the dense
product. Cosines are fp32 whatever the trainer precision.
"""

import torch
import torch.nn.functional as F

from src.losses.cosine_gather import cosine_at
from src.model.model_utils import split_point_features


def identity_channels(cfg, feats):
    """Return the part-identity channels (excluding the trailing pose-code block when active)."""
    return split_point_features(cfg, feats)[0]


def _unit_rows(feats):
    """(B, N, C) fp32 unit vectors; the zero clamp matches F.cosine_similarity's eps."""
    return F.normalize(feats.float(), dim=-1, eps=1e-8)


def _rows(x, idx):
    """x (B, N, C) gathered at idx (B, M) -> (B, M, C)."""
    return x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


def _tree_distance(kinematic_distance, anchor_part, neg_part):
    """(B, M, K) tree distance between each anchor's part and its negatives' parts."""
    b = torch.arange(neg_part.shape[0], device=neg_part.device).view(-1, 1, 1)
    return kinematic_distance[b, anchor_part.unsqueeze(-1), neg_part].float()


def _draw(candidates, weights, n):
    """n rows per anchor drawn with replacement from candidates (B, M, K) by weights (B, M, K)."""
    B, M, K = candidates.shape
    pick = torch.multinomial(weights.reshape(B * M, K), n, replacement=True).view(B, M, n)  # fmt: skip
    return candidates.gather(2, pick)


def _mine(
    counts,
    feat_topk,
    rows_a,
    unit,
    pc,
    pos,
    neg_idx,
    part_id,
    anchor_idx,
    kinematic_distance,
):
    """(B, M, n_neg_tot) negative rows mined from the candidates neg_idx (B, M, K), strategies mixed by
    counts = (uniform, 3D-hard, feature-hard, tree-adjacent 3D-hard). rows_a (B, M, C) unit anchor
    features; unit (B, N, C) and pc (B, N, 3) the cloud the candidates and positives pos (B, M) are read
    in. An anchor with no tree-adjacent candidate among its K draws 3D-hard instead."""
    eps = 1e-8
    n_rand, n_hard, n_feat, n_adj = counts
    B, M, K = neg_idx.shape
    with torch.no_grad():
        if n_hard > 0 or n_adj > 0:
            dist = torch.linalg.vector_norm(
                _rows(pc, neg_idx.reshape(B, -1)).view(B, M, K, 3)
                - _rows(pc, pos).unsqueeze(2),
                dim=-1,
            )
            hard_w = 1.0 / (dist + eps)
        picks = []
        if n_hard > 0:
            picks.append(_draw(neg_idx, hard_w, n_hard))
        if n_rand > 0:
            picks.append(
                _draw(neg_idx, torch.ones_like(neg_idx, dtype=torch.float32), n_rand)
            )
        if n_feat > 0:
            feat_dist = (1.0 - cosine_at(rows_a, unit, neg_idx)).clamp_min(0.0)
            if feat_topk:
                # the n_feat distinct hardest candidates instead of a weighted draw with replacement
                top = feat_dist.topk(
                    n_feat, dim=2, largest=False
                ).indices  # (B, M, n_feat)
                picks.append(neg_idx.gather(2, top))
            else:
                picks.append(_draw(neg_idx, 1.0 / (feat_dist + eps), n_feat))
        if n_adj > 0:
            tree = _tree_distance(
                kinematic_distance,
                part_id.gather(1, anchor_idx),
                part_id.gather(1, neg_idx.reshape(B, -1)).view(B, M, K),
            )
            adj_w = torch.where(tree == 1, hard_w, 0.0)
            has_adj = adj_w.sum(-1, keepdim=True) > 0
            picks.append(_draw(neg_idx, torch.where(has_adj, adj_w, hard_w), n_adj))
        return torch.cat(picks, dim=2)


def hierarchical_infonce(raw_ab, raw_ac, raw_bc, tree_dist, logit_scale, alpha):
    """Symmetric InfoNCE with a tree-distance margin delta_k = alpha * max(t_k - 1, 0) on each negative.

        L = -1/2 [ log s(A,B)/(s(A,B) + sum_k s~(A,C_k))
                 + log s(A,B)/(s(A,B) + sum_k s~(B,C_k)) ]

    s(u,v) = exp(cos * logit_scale), s~ the same with delta added to the cosine; each side is the
    cross-entropy of the positive against its negatives, through logsumexp so the gradient never
    vanishes however small the positive's probability. raw_ab (B, M) and raw_ac, raw_bc, tree_dist
    (B, M, K) are raw cosines and tree distances. Returns (loss, acc, acc_closest, hier_align): acc is
    the fraction of negatives the positive outranks, acc_closest the fraction of anchors beating the
    hardest one (both margin-adjusted), hier_align the negated Pearson correlation between tree
    distance and the raw cosine.
    """
    delta = alpha * (tree_dist - 1.0).clamp_min(0.0)
    l_ab = raw_ab * logit_scale  # (B, M)
    l_ac = (raw_ac + delta) * logit_scale  # (B, M, K)
    l_bc = (raw_bc + delta) * logit_scale
    pos = l_ab.unsqueeze(-1)
    loss_a = torch.logsumexp(torch.cat([pos, l_ac], dim=-1), dim=-1) - l_ab
    loss_b = torch.logsumexp(torch.cat([pos, l_bc], dim=-1), dim=-1) - l_ab
    loss = 0.5 * (loss_a + loss_b)
    acc = ((pos > l_ac) & (pos > l_bc)).float().mean()
    closest = torch.maximum(l_ac.max(-1).values, l_bc.max(-1).values)
    acc_closest = (l_ab > closest).float().mean()
    with torch.no_grad():
        x = tree_dist.reshape(-1) - tree_dist.mean()
        y = raw_ac.detach().reshape(-1) - raw_ac.detach().mean()
        hier_align = -(x * y).sum() / (x.norm() * y.norm()).clamp_min(1e-12)
    return loss.mean(), acc, acc_closest, hier_align


def calc_triplet_loss(
    cfg,
    logit_scale,
    feats,
    pc,
    part_id,
    anchor_idx,
    pos_idx,
    neg_idx,
    kinematic_distance,
    counts=None,
):
    """Mine each anchor's negatives from its candidate rows, then hierarchical InfoNCE.

    feats (B, N, C) point features, pose-code block included; pc (B, N, 3);
    part_id (B, N); anchor_idx (B, M); pos_idx (B, M, 1) the positive row and
    neg_idx (B, M, K) the candidate rows; kinematic_distance (B, L, L). The four
    mining strategies (3D-hard, uniform, feature-hard, tree-adjacent 3D-hard, the
    last drawing 3D-hard for an anchor with no adjacent candidate) are mixed by
    count; `counts` ({n_neg_*: int}, the negatives curriculum) overrides the cfg counts.
    Returns (loss, acc, acc_closest, hier_align).
    """
    B = neg_idx.shape[0]
    n_rand, n_hard, n_feat, n_adj = (
        counts[k] if counts else getattr(cfg, k)
        for k in ("n_neg_random", "n_neg_hard_pc", "n_neg_feat_pc", "n_neg_adj_pc")
    )

    anchor_idx, neg_idx = anchor_idx.long(), neg_idx.long()  # int32 on the wire
    pos = pos_idx.squeeze(2).long()  # (B, M)
    unit = _unit_rows(identity_channels(cfg, feats))
    rows_a = _rows(unit, anchor_idx)  # (B, M, C)
    picks = _mine(
        (n_rand, n_hard, n_feat, n_adj),
        cfg.n_neg_feat_topk,
        rows_a,
        unit,
        pc,
        pos,
        neg_idx,
        part_id,
        anchor_idx,
        kinematic_distance,
    )

    cos_a = cosine_at(rows_a, unit, torch.cat([pos.unsqueeze(-1), picks], dim=2))
    raw_ab, raw_ac = cos_a[..., 0], cos_a[..., 1:]
    raw_bc = cosine_at(_rows(unit, pos), unit, picks)

    tree_dist = _tree_distance(
        kinematic_distance,
        part_id.gather(1, anchor_idx),
        part_id.gather(1, picks.reshape(B, -1)).view_as(picks),
    )
    return hierarchical_infonce(
        raw_ab,
        raw_ac,
        raw_bc,
        tree_dist,
        logit_scale,
        cfg.loss.hierarchical_infonce_alpha,
    )


def calc_cross_pose_infonce(
    cfg,
    logit_scale,
    feats_a,
    feats_b,
    pc_b,
    part_id,
    anchor_idx,
    neg_idx,
    kinematic_distance,
):
    """InfoNCE across two articulation states: row i of the pose-b cloud is row i of pose a moved.

    feats_a, feats_b (B, N, C) the two clouds' features; pc_b (B, N, 3) the pose-b cloud;
    part_id (B, N); anchor_idx (B, M); neg_idx (B, M, K) candidate rows, of which n_neg_xpose
    uniform per anchor plus the n_neg_xpose_* mined ones (3D distances to the positive and
    tree adjacency in pose b, feature hardness against the pose-a anchor); kinematic_distance
    (B, L, L). Anchors read pose a, positives and negatives pose b. Returns (loss, acc, acc_closest).
    """
    anchor_idx, neg_idx = anchor_idx.long(), neg_idx.long()  # int32 on the wire
    B, M, K = neg_idx.shape
    unit_a = _unit_rows(identity_channels(cfg, feats_a))
    unit_b = _unit_rows(identity_channels(cfg, feats_b))
    rows_a = _rows(unit_a, anchor_idx)  # (B, M, C)
    picks = []
    if cfg.n_neg_xpose > 0:
        picks.append(neg_idx.gather(2, torch.randint(0, K, (B, M, cfg.n_neg_xpose), device=neg_idx.device)))  # fmt: skip
    mined = (
        0,
        cfg.n_neg_xpose_hard_pc,
        cfg.n_neg_xpose_feat_pc,
        cfg.n_neg_xpose_adj_pc,
    )
    if any(mined):
        picks.append(
            _mine(
                mined,
                cfg.n_neg_xpose_feat_topk,
                rows_a,
                unit_b,
                pc_b,
                anchor_idx,
                neg_idx,
                part_id,
                anchor_idx,
                kinematic_distance,
            )
        )
    picks = torch.cat(picks, dim=2)  # (B, M, n_neg_tot)
    cos_a = cosine_at(rows_a, unit_b, torch.cat([anchor_idx.unsqueeze(-1), picks], dim=2))  # fmt: skip
    raw_ab, raw_ac = cos_a[..., 0], cos_a[..., 1:]
    raw_bc = cosine_at(_rows(unit_b, anchor_idx), unit_b, picks)
    tree_dist = _tree_distance(
        kinematic_distance,
        part_id.gather(1, anchor_idx),
        part_id.gather(1, picks.reshape(B, -1)).view_as(picks),
    )
    loss, acc, acc_closest, _ = hierarchical_infonce(
        raw_ab,
        raw_ac,
        raw_bc,
        tree_dist,
        logit_scale,
        cfg.loss.hierarchical_infonce_alpha,
    )
    return loss, acc, acc_closest
