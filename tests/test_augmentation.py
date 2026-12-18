"""URDFDataset._draw_similarity / _apply_similarity and the `augment` config group.

Train-only flags; the exact screw push-forward under every subset of
{rotation, scale, translation}; joint_scale, normals and the |coord| <= 1
bound; and the drawn distributions. CPU only, no corpus needed.
"""

import sys
from types import SimpleNamespace

import numpy as np

from src.data.loaders.base import NORMALIZE_PADDING, URDFDataset

# Must track configs/config.yaml; test_shipped_yaml_enables_the_gaussian_jitter
# asserts it.
TRANSLATION_STD = 0.036
SCALE_STD = 0.025
SCALE_CLIP_SIGMA = 2.0


def apply_global(ds, points, normals, metadata):
    """One draw applied to one cloud."""
    return ds._apply_similarity(points, normals, metadata, *ds._draw_similarity())


def make_dataset(
    global_se3=False,
    rot_max_deg=180.0,
    trans_max=0.05,
    random_translation=False,
    translation_std=TRANSLATION_STD,
    random_scale=False,
    scale_std=SCALE_STD,
    scale_clip_sigma=SCALE_CLIP_SIGMA,
    seed=0,
    is_train=True,
):
    """A bare URDFDataset carrying only the attributes the augmentation reads."""
    ds = object.__new__(URDFDataset)
    ds.rng = np.random.default_rng(seed)
    ds.augment_global_se3 = bool(global_se3) and is_train
    ds.augment_rot_z90 = False
    ds.augment_rot_max_deg = rot_max_deg
    ds.augment_trans_max = trans_max
    ds.augment_random_translation = bool(random_translation) and is_train
    ds.augment_translation_std = translation_std
    ds.augment_random_scale = bool(random_scale) and is_train
    ds.augment_scale_std = scale_std
    ds.augment_scale_clip_sigma = scale_clip_sigma
    ds.augment_transform = (
        ds.augment_global_se3
        or ds.augment_random_translation
        or ds.augment_random_scale
    )
    return ds


def make_cfg(
    global_se3=False,
    rot_z90=False,
    random_translation=False,
    random_scale=False,
    pair_rot_independent=True,
    sample_pair=False,
    pair_correspondence=False,
    **loss,
):
    """The cfg keys _init_pose_and_augmentation reads, at the shipped strengths."""
    loss = {"use_barrier": False, **loss}
    return SimpleNamespace(
        dataset=SimpleNamespace(
            eval_pose="random",
            train_pose_dist="uniform",
            train_pose_beta_a=0.5,
            train_pose_beta_b=0.5,
            train_rest_prob=0.0,
            sample_pair=sample_pair,
            pair_correspondence=pair_correspondence,
            pair_coupling="independent",
            pair_gap_frac=0.1,
            pair_global_prob=0.2,
            pair_rest_prob=0.25,
        ),
        augment=SimpleNamespace(
            global_se3=global_se3,
            rot_z90=rot_z90,
            pair_rot_independent=pair_rot_independent,
            random_translation=random_translation,
            random_scale=random_scale,
            rot_max_deg=180.0,
            trans_max=0.05,
            translation_std=TRANSLATION_STD,
            scale_std=SCALE_STD,
            scale_clip_sigma=SCALE_CLIP_SIGMA,
        ),
        loss=SimpleNamespace(**loss),
    )


def from_cfg(is_train=True, **kw):
    """Run only the flag wiring of URDFDataset.__init__ against a cfg."""
    ds = object.__new__(URDFDataset)
    ds._init_pose_and_augmentation(make_cfg(**kw), is_train)
    return ds


# Every subset of the three transform flags, as kwargs for make_dataset.
FLAG_SUBSETS = [
    {"global_se3": True},
    {"random_scale": True},
    {"random_translation": True},
    {"global_se3": True, "random_scale": True},
    {"global_se3": True, "random_translation": True},
    {"random_scale": True, "random_translation": True},
    {"global_se3": True, "random_scale": True, "random_translation": True},
]


def make_metadata(n_links=4, seed=0):
    """Returns link_twists (n_links, 6), link_joint_class (n_links,) long and
    link_joint_scale (n_links, 1); classes are fixed/prismatic/revolute/revolute."""
    rng = np.random.default_rng(seed)
    twists = rng.normal(size=(n_links, 6)).astype(np.float32)
    joint_class = np.array([0, 1, 2, 2][:n_links], dtype=np.int64)
    joint_scale = np.where(
        joint_class[:, None] == 1, 3.0, np.where(joint_class[:, None] == 2, np.pi, 1.0)
    ).astype(np.float32)
    return {
        "link_twists": twists,
        "link_joint_class": joint_class,
        "link_joint_scale": joint_scale,
    }


def unit_cloud(n=2000, seed=0):
    """Returns (n, 3) float32 laid out like the base normalization: bbox centred
    at the origin, max extent 1.8."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-1.0, 1.0, size=(n, 3))
    bbmin, bbmax = pts.min(axis=0), pts.max(axis=0)
    center = (bbmin + bbmax) * 0.5
    scale = 2.0 * 0.9 / float((bbmax - bbmin).max())
    return ((pts - center) * scale).astype(np.float32)


def test_augmentation_is_train_only():
    """Val never augments even with every flag set, so its distribution stays fixed."""
    kw = dict(global_se3=True, random_translation=True, random_scale=True)
    train = from_cfg(is_train=True, **kw)
    val = from_cfg(is_train=False, **kw)
    assert train.augment_global_se3
    assert train.augment_random_translation and train.augment_random_scale
    assert train.augment_transform
    assert not val.augment_global_se3
    assert not val.augment_random_translation and not val.augment_random_scale
    assert not val.augment_transform


def test_flags_are_independent():
    """Each switch works alone, and augment_transform fires for any geometric one."""
    b = from_cfg(global_se3=True)
    c = from_cfg(random_translation=True)
    d = from_cfg(random_scale=True)
    assert b.augment_global_se3 and b.augment_transform
    assert c.augment_random_translation and not c.augment_global_se3
    assert c.augment_transform and not c.augment_random_scale
    assert d.augment_random_scale and not d.augment_global_se3
    assert d.augment_transform and not d.augment_random_translation


def _yaml_augment_block():
    """The `augment:` block of configs/config.yaml as a {key: raw value} dict."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    text = (root / "configs/config.yaml").read_text()
    block = text.split("\naugment:", 1)[1].split("\n\n", 1)[0]
    return dict(re.findall(r"^\s+(\w+):\s*([\w.]+)", block, flags=re.M))


def test_shipped_yaml_enables_the_gaussian_jitter():
    """The shipped yaml has jitter, scale and z90 on, SE(3) off, with this file's strengths."""
    got = _yaml_augment_block()
    assert got["random_translation"] == "true", got
    assert got["random_scale"] == "true", got
    assert got["rot_z90"] == "true", got
    assert got["global_se3"] == "false", got
    assert float(got["translation_std"]) == TRANSLATION_STD, got
    assert float(got["scale_std"]) == SCALE_STD, got
    assert float(got["scale_clip_sigma"]) == SCALE_CLIP_SIGMA, got


def test_translation_std_is_the_paper_value_in_our_box():
    """translation_std is Particulate's N(0, 0.02) rescaled from a unit box to 2 * normalize_padding."""
    paper_extent, paper_std = 1.0, 0.02
    ds = make_dataset(random_translation=True)
    our_extent = 2.0 * NORMALIZE_PADDING
    assert np.isclose(ds.augment_translation_std, paper_std * our_extent / paper_extent)


def test_scale_support_matches_the_paper_range():
    """The +-clip_sigma support is exactly [0.95, 1.05] and draws are redrawn, not clipped."""
    ds = make_dataset(random_scale=True, seed=3)
    lo = 1.0 - SCALE_CLIP_SIGMA * SCALE_STD
    hi = 1.0 + SCALE_CLIP_SIGMA * SCALE_STD
    assert np.isclose(lo, 0.95) and np.isclose(hi, 1.05), (lo, hi)

    from src.data.loaders.augmentation import scale_jitter

    draws = np.array(
        [
            scale_jitter(ds.rng, ds.augment_scale_std, ds.augment_scale_clip_sigma)
            for _ in range(4000)
        ]
    )
    assert draws.min() >= lo and draws.max() <= hi, (draws.min(), draws.max())
    # Redraw, not clip: no mass piles up on the endpoints.
    assert np.abs(draws - lo).min() > 1e-6 and np.abs(draws - hi).min() > 1e-6
    # 2-sigma truncation removes ~5% of the mass and shrinks sd by ~7%.
    assert abs(draws.mean() - 1.0) < 3e-3, draws.mean()
    assert 0.86 * SCALE_STD < draws.std() < SCALE_STD, draws.std()


def test_translation_is_gaussian_and_isotropic():
    """The translation is per-axis N(0, translation_std) with only the headroom clip biting."""
    ds = make_dataset(random_translation=True, seed=4)
    T = np.array(
        [
            apply_global(ds, unit_cloud(seed=1), None, make_metadata())[4]
            for _ in range(3000)
        ]
    )
    assert np.abs(T.mean(axis=0)).max() < 4e-3, T.mean(axis=0)
    # Scale off: the clip sits at 0.1 = 2.8 sigma, so sd is barely reduced.
    assert np.all(T.std(axis=0) > 0.95 * TRANSLATION_STD), T.std(axis=0)
    assert np.all(T.std(axis=0) <= TRANSLATION_STD * 1.05), T.std(axis=0)
    assert np.abs(T).max() <= 1.0 - NORMALIZE_PADDING + 1e-12


def test_twist_pushforward_matches_velocity_field():
    """v' + omega' x y == s R (v + omega x x) for every link, point and flag subset."""
    for i, flags in enumerate(FLAG_SUBSETS):
        ds = make_dataset(seed=7 + i, **flags)
        points = unit_cloud(seed=1)
        metadata = make_metadata(seed=2)
        twists = metadata["link_twists"].astype(np.float64)

        out, _, meta_out, R, T, s = apply_global(ds, points, None, metadata)
        new_twists = meta_out["link_twists"].astype(np.float64)

        assert np.allclose(
            out, (s * (points.astype(np.float64) @ R.T) + T), atol=1e-5
        ), flags

        x = points.astype(np.float64)
        y = out.astype(np.float64)
        for k in range(len(twists)):
            omega, v = twists[k, :3], twists[k, 3:]
            omega_new, v_new = new_twists[k, :3], new_twists[k, 3:]
            want = s * (v[None, :] + np.cross(omega[None, :], x)) @ R.T
            got = v_new[None, :] + np.cross(omega_new[None, :], y)
            assert np.allclose(got, want, atol=1e-5), (
                flags,
                k,
                np.abs(got - want).max(),
            )


def test_scale_only_reports_the_scale_it_applied():
    """A pure scale gives R = I, T = 0 and a cloud exactly s times the input."""
    ds = make_dataset(random_scale=True, seed=12)
    points = unit_cloud(seed=2)
    seen = set()
    for _ in range(20):
        out, _, _, R, T, s = apply_global(ds, points, None, make_metadata())
        assert np.array_equal(R, np.eye(3))
        assert np.array_equal(T, np.zeros(3))
        assert 0.95 <= s <= 1.05, s
        assert np.allclose(out, points.astype(np.float64) * s, atol=1e-6)
        seen.add(round(float(s), 9))
    assert len(seen) == 20, "every sample should draw its own scale"


def test_translation_only_leaves_the_shape_alone():
    """A pure translation gives R = I, s = 1 and touches no axis direction or joint_scale."""
    ds = make_dataset(random_translation=True, seed=13)
    points = unit_cloud(seed=3)
    out, _, meta_out, R, T, s = apply_global(ds, points, None, make_metadata(seed=1))
    assert np.array_equal(R, np.eye(3)) and s == 1.0
    assert np.allclose(out, points.astype(np.float64) + T, atol=1e-6)
    assert np.allclose(
        meta_out["link_twists"][:, :3],
        make_metadata(seed=1)["link_twists"][:, :3],
        atol=1e-6,
    )
    assert np.allclose(
        meta_out["link_joint_scale"],
        make_metadata(seed=1)["link_joint_scale"],
        atol=1e-6,
    )


def test_joint_scale_follows_the_rescale():
    """Prismatic joint_scale picks up 1/s; revolute and fixed keep theirs; input is not mutated."""
    for i, flags in enumerate(FLAG_SUBSETS):
        ds = make_dataset(seed=8 + i, **flags)
        metadata = make_metadata(seed=3)
        before = metadata["link_joint_scale"].copy()
        _, _, meta_out, _, _, s = apply_global(ds, unit_cloud(seed=4), None, metadata)
        after = meta_out["link_joint_scale"]
        joint_class = metadata["link_joint_class"]
        assert np.allclose(
            after[joint_class == 1], before[joint_class == 1] / s, atol=1e-6
        ), flags
        assert np.allclose(
            after[joint_class != 1], before[joint_class != 1], atol=1e-6
        ), flags
        assert np.allclose(metadata["link_joint_scale"], before), flags


def test_normals_rotate_and_stay_unit():
    """Normals follow R, stay unit, and ignore s and T."""
    rng = np.random.default_rng(11)
    normals = rng.normal(size=(2000, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    for i, flags in enumerate(FLAG_SUBSETS):
        ds = make_dataset(seed=9 + i, **flags)
        _, out_normals, _, R, _, _ = apply_global(
            ds, unit_cloud(seed=5), normals.astype(np.float32), make_metadata(seed=6)
        )
        assert np.allclose(np.linalg.norm(out_normals, axis=1), 1.0, atol=1e-5)
        assert np.allclose(out_normals, normals @ R.T, atol=1e-5), flags


def test_augmented_cloud_stays_inside_the_triplane():
    """|coord| <= 1 for every point, draw and flag subset (the plane scatter clamps beyond it)."""
    for flags in FLAG_SUBSETS:
        worst = 0.0
        for seed in range(50):
            ds = make_dataset(seed=seed, trans_max=0.05, **flags)
            out, _, _, _, _, _ = apply_global(
                ds, unit_cloud(seed=seed + 100), None, make_metadata(seed=seed)
            )
            worst = max(worst, float(np.abs(out).max()))
        assert worst <= 1.0, (flags, worst)
        assert worst > 0.9, (flags, f"expected the cloud to fill the box: {worst}")


def test_global_se3_alone_is_unchanged_by_the_new_flags():
    """global_se3 alone is bit-identical to the legacy body, rng consumption included."""
    for seed in range(10):
        ds = make_dataset(global_se3=True, seed=seed)
        points = unit_cloud(seed=seed + 200)
        out, _, _, R_new, T_new, s_new = apply_global(
            ds, points, None, make_metadata(seed=seed)
        )

        # The legacy body, verbatim, driven by an identically seeded rng.
        from src.data.loaders.augmentation import random_euler_rotation

        legacy = make_dataset(global_se3=True, seed=seed)
        R = random_euler_rotation(legacy.rng, legacy.augment_rot_max_deg)
        rotated = points.astype(np.float64) @ R.T
        bbmin, bbmax = rotated.min(axis=0), rotated.max(axis=0)
        center = (bbmin + bbmax) * 0.5
        extent = float((bbmax - bbmin).max())
        s = 1.0 if extent < 1e-12 else (2.0 * NORMALIZE_PADDING / extent)
        trans_max = min(legacy.augment_trans_max, 1.0 - NORMALIZE_PADDING)
        t = legacy.rng.uniform(-trans_max, trans_max, size=3)
        want = (rotated - center[None, :]) * s + t[None, :]

        assert np.array_equal(R_new, R), seed
        assert s_new == s, seed
        assert np.array_equal(T_new, t - s * center), seed
        assert np.array_equal(out, want.astype(np.float32)), seed


def test_rot_z90_is_exact_quarter_turn():
    """rot_z90 draws one of the four exact quarter turns and pushes twists through exactly."""
    seen = set()
    for seed in range(12):
        ds = make_dataset(seed=seed)
        ds.augment_global_se3 = False
        ds.augment_rot_z90 = True
        ds.augment_random_translation = False
        ds.augment_random_scale = False
        ds.augment_transform = True
        pts = np.array([[0.9, 0.3, -0.5], [-0.2, 0.8, 0.1]])
        twists = np.array([[0.0, 0.0, 1.0, 0.2, -0.1, 0.0]], dtype=np.float32)
        meta = {
            "link_twists": twists.copy(),
            "link_joint_class": np.array([2]),
            "link_joint_scale": np.array([[np.pi]], dtype=np.float32),
        }
        out, _, meta2, R, T, s = apply_global(ds, pts.copy(), None, meta)
        assert s == 1.0 and np.allclose(T, 0.0)
        # R is an exact signed permutation fixing z.
        assert np.allclose(np.abs(R), np.abs(R).round())
        assert np.allclose(R[2], [0, 0, 1]) and np.allclose(R[:, 2], [0, 0, 1])
        assert np.allclose(out, pts @ R.T)
        # A z-axis omega is invariant under z-rotations.
        assert np.allclose(meta2["link_twists"][0, :3], [0, 0, 1], atol=1e-12)
        seen.add(int(round(np.degrees(np.arctan2(R[1, 0], R[0, 0])))) % 360)
    assert seen == {0, 90, 180, 270}, seen


def test_random_z90_covers_all_four_turns_exactly():
    """_random_z90 (shared by rot_z90 and the independent pair rotation) is an exact quarter turn."""
    from src.data.loaders.augmentation import random_z90

    seen = set()
    ds = make_dataset(seed=3)
    for _ in range(40):
        R = random_z90(ds.rng)
        assert R.dtype == np.float64
        assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)
        assert np.allclose(R[2], [0, 0, 1]) and np.allclose(R[:, 2], [0, 0, 1])
        assert np.array_equal(R, R.round())
        seen.add(int(round(np.degrees(np.arctan2(R[1, 0], R[0, 0])))) % 360)
    assert seen == {0, 90, 180, 270}, seen


def _pair(**kw):
    return {"rot_z90": True, "sample_pair": True, "pair_correspondence": True, **kw}


def test_pair_rot_independent_default_on_under_z90_pair():
    """Independent pair rotation is on by default, and only with rot_z90 + pair_correspondence."""
    assert from_cfg(**_pair()).augment_pair_rot_independent is True
    assert from_cfg(**_pair(rot_z90=False)).augment_pair_rot_independent is False
    assert (
        from_cfg(**_pair(pair_rot_independent=False)).augment_pair_rot_independent
        is False
    )
    assert from_cfg(is_train=False, **_pair()).augment_pair_rot_independent is False


def test_pair_rot_independent_rejects_one_frame_losses():
    """The barrier terms read pc and pc_pair in one frame, so the loader refuses the combination."""
    import pytest

    with pytest.raises(ValueError, match="pair_rot_independent"):
        from_cfg(**_pair(use_barrier=True))
    ds = from_cfg(**_pair(pair_rot_independent=False, use_barrier=True))
    assert ds.augment_pair_rot_independent is False


def test_rot_z90_and_global_se3_are_exclusive():
    import pytest

    with pytest.raises(ValueError, match="exclusive"):
        from_cfg(rot_z90=True, global_se3=True)


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as exc:
            failures += 1
            print(f"FAIL {test.__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
