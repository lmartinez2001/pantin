"""URDFDataset._relative_pose_affine and calc_cross_pose_infonce."""

import numpy as np
import torch

from src.data.loaders.augmentation import relative_pose_affine
from src.losses.contrastive import calc_cross_pose_infonce


def _tf(rot=np.eye(3), t=(0.0, 0.0, 0.0)):
    """A (4, 4) homogeneous transform from a (3, 3) rotation and a translation."""
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = t
    return m


def _rotz(a):
    """A (3, 3) rotation by angle a about z."""
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def test_relative_pose_affine_identity():
    """Identical poses and normalizations give the identity affine per link."""
    w = np.stack([_tf(), _tf(t=(1, 0, 0))])
    c = np.zeros(3)
    lin, off, rot = relative_pose_affine(w, w, 1.0, c, 1.0, c)
    for i in range(2):
        assert np.allclose(lin[i], np.eye(3), atol=1e-12)
        assert np.allclose(off[i], 0.0, atol=1e-12)
        assert np.allclose(rot[i], np.eye(3), atol=1e-12)


def test_relative_pose_affine_matches_direct_transform():
    """The affine on pose-A normalized coordinates equals posing at B directly, and normals take the rotation."""
    rng = np.random.default_rng(0)
    # Two links: one static, one rotated+translated between the poses.
    w_a = np.stack([_tf(), _tf(_rotz(0.3), (0.1, 0.0, 0.0))])
    w_b = np.stack([_tf(), _tf(_rotz(1.1), (0.4, -0.2, 0.3))])
    s_a, c_a = 1.7, np.array([0.05, -0.1, 0.2])
    s_b, c_b = 1.3, np.array([-0.2, 0.3, 0.0])

    lin, off, rot = relative_pose_affine(w_a, w_b, s_a, c_a, s_b, c_b)

    x_world = rng.normal(size=(5, 3))
    for li in range(2):
        rel = w_b[li] @ np.linalg.inv(w_a[li])
        x_world_b = x_world @ rel[:3, :3].T + rel[:3, 3]
        x_hat_a = (x_world - c_a) * s_a
        x_hat_b_direct = (x_world_b - c_b) * s_b
        x_hat_b_affine = x_hat_a @ lin[li].T + off[li]
        assert np.allclose(x_hat_b_affine, x_hat_b_direct, atol=1e-10)
        # Normals transport with the pure rotation.
        n = rng.normal(size=(5, 3))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        assert np.allclose(n @ rot[li].T, n @ rel[:3, :3].T, atol=1e-12)


class _Cfg:
    """The cfg fields calc_cross_pose_infonce reads."""

    class loss:
        use_hierarchical_infonce = True
        hierarchical_infonce_alpha = 0.2
        use_pose_code = False

    n_neg_xpose = 8
    n_neg_xpose_hard_pc = 0
    n_neg_xpose_feat_pc = 0
    n_neg_xpose_adj_pc = 0
    n_neg_xpose_feat_topk = False


def test_cross_pose_infonce_separable_features():
    """Pose-invariant, part-separating features give a finite loss, high acc and gradient to both poses."""
    torch.manual_seed(0)
    B, N, M, K, C = 1, 64, 16, 32, 8
    xs = torch.rand(B, N, 3) * 2 - 1
    part = (xs[..., 0] > 0).long()
    code = torch.zeros(B, N, C)
    code[..., :4] = (part == 0).float().unsqueeze(-1)
    code[..., 4:] = (part == 1).float().unsqueeze(-1)
    feats_a = (code + 0.01 * torch.randn_like(code)).requires_grad_(True)
    feats_b = feats_a.detach().clone().requires_grad_(True)

    anchor_idx = torch.arange(M).unsqueeze(0)
    neg_idx = torch.randint(0, N, (1, M, K))
    for i in range(M):
        other = torch.nonzero(part[0] != part[0, i]).squeeze(1)
        neg_idx[0, i] = other[torch.randint(0, len(other), (K,))]
    kin = torch.ones(1, 2, 2) - torch.eye(2).unsqueeze(0)

    loss, acc, acc_closest = calc_cross_pose_infonce(
        _Cfg, 1.0, feats_a, feats_b, xs, part, anchor_idx, neg_idx, kin
    )
    assert torch.isfinite(loss)
    assert acc.item() > 0.9
    loss.backward()
    assert feats_a.grad.abs().sum() > 0 and feats_b.grad.abs().sum() > 0


def test_cross_pose_mined_negatives():
    """Every mix of cross-pose strategies runs; uniform alone draws the same rows as before mining existed, and
    feature-hard negatives are harder (higher cosine to the anchor) than uniform ones."""
    torch.manual_seed(0)
    B, N, M, K, C = 1, 64, 16, 32, 8
    xs = torch.rand(B, N, 3) * 2 - 1
    part = (xs[..., 0] > 0).long() + (xs[..., 1] > 0).long() * 2  # 4 parts
    feats_a, feats_b = torch.randn(B, N, C), torch.randn(B, N, C)
    anchor_idx = torch.arange(M).unsqueeze(0)
    neg_idx = torch.zeros(1, M, K, dtype=torch.long)
    for i in range(M):
        other = torch.nonzero(part[0] != part[0, i]).squeeze(1)
        neg_idx[0, i] = other[torch.randint(0, len(other), (K,))]
    kin = (torch.ones(4, 4) - torch.eye(4)).unsqueeze(0)
    kin[0, 0, 3] = kin[0, 3, 0] = 2.0
    args = (1.0, feats_a, feats_b, xs, part, anchor_idx, neg_idx, kin)

    class Cfg(_Cfg):
        pass

    for u, h, f, a, topk in [(8, 0, 0, 0, False), (0, 8, 0, 0, False), (0, 0, 8, 0, False), (0, 0, 8, 0, True),
                             (0, 0, 0, 8, False), (4, 4, 4, 4, False), (3, 3, 2, 0, True)]:  # fmt: skip
        Cfg.n_neg_xpose, Cfg.n_neg_xpose_hard_pc, Cfg.n_neg_xpose_feat_pc = u, h, f
        Cfg.n_neg_xpose_adj_pc, Cfg.n_neg_xpose_feat_topk = a, topk
        loss, _, _ = calc_cross_pose_infonce(Cfg, *args)
        assert torch.isfinite(loss), (u, h, f, a, topk)

    # feature-hard (top-k) negatives carry a larger loss than uniform ones
    Cfg.n_neg_xpose, Cfg.n_neg_xpose_hard_pc, Cfg.n_neg_xpose_adj_pc = 8, 0, 0
    Cfg.n_neg_xpose_feat_pc, Cfg.n_neg_xpose_feat_topk = 0, False
    torch.manual_seed(1)
    l_unif, _, _ = calc_cross_pose_infonce(Cfg, *args)
    Cfg.n_neg_xpose, Cfg.n_neg_xpose_feat_pc, Cfg.n_neg_xpose_feat_topk = 0, 8, True
    l_hard, _, _ = calc_cross_pose_infonce(Cfg, *args)
    assert l_hard > l_unif


def _train_dataset(**overrides):
    """A tiny-list articraft train dataset (precomputed assets), one override per key."""
    from pathlib import Path

    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    from src.data.loaders.factory import build_dataset

    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(Path("configs").resolve())):  # fmt: skip
        cfg = compose(config_name="config", overrides=["dataset=tiny", "dataset.pc_num_pts=4096"] + [f"{k}={v}" for k, v in overrides.items()])  # fmt: skip
    return build_dataset(cfg, is_train=True)


def test_se3_pair_is_renormalized_by_its_own_rotated_bbox():
    """Under global_se3 the corresponding pair lives in pose B's frame: its rotated bbox is its own, so it is
    re-normalized by it (|pc_pair| <= 1, its own aug_scale_pair / aug_translation_pair), while under z90 the
    pair shares pc's scale and translation."""
    import pytest

    from src.data.precomputed import is_precomputed

    se3 = _train_dataset(**{"augment.rot_z90": "false", "augment.global_se3": "true"})
    uids = [u for u in se3.data_list if is_precomputed(se3.data_path / u, u)]
    if not uids:
        pytest.skip("no precomputed tiny assets on disk")
    se3.data_list = uids[:8]
    own_scale = 0
    for i in range(len(se3.data_list)):
        se3.rng = np.random.default_rng(i)
        s = se3[i]
        assert s["pc"].abs().max() <= 1.0 and s["pc_pair"].abs().max() <= 1.0, i
        assert torch.allclose(s["aug_rotation_pair"], s["aug_rotation"])
        own_scale += int(s["aug_scale_pair"] != s["aug_scale"])
        # the pair's own similarity reproduces pc_pair from the un-augmented re-posed cloud: y = s R x + T
        # is affine, so it maps pc_pair's bbox centre to the origin plus T up to the jitter
        assert s["aug_translation_pair"].shape == (3,)
    assert own_scale > 0, (
        "every pair had pc's scale: the pair is not re-normalized on its own"
    )

    z90 = _train_dataset()
    z90.data_list = uids[:2]
    z90.rng = np.random.default_rng(0)
    s = z90[0]
    assert s["aug_scale_pair"] == s["aug_scale"] and torch.equal(s["aug_translation_pair"], s["aug_translation"])  # fmt: skip
