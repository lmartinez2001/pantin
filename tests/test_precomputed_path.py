"""The precomputed asset reproduces the URDF: `asset_from_urdf` and `load_asset` agree on every array,
and a full sample under either source has the same shapes and part masses. Needs a corpus with a few
precomputed assets on disk (scripts/py/precompute_dataset.py --limit N); skips otherwise.
"""

from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from src.data.loaders.factory import build_dataset
from src.data.precomputed import is_precomputed, load_asset, same_topology
from src.data.urdf_asset import asset_from_urdf


def build(group, **dataset_overrides):
    from src.data.loaders.factory import CORPORA

    if not Path(CORPORA[group][1]).is_dir():
        pytest.skip(f"no {group} corpus under datasets/")
    """A train dataset of the corpus `group`, pairing and augmentation off."""
    overrides = [f"dataset={group}", "dataset.max_parts=0", "dataset.max_samples=0",
                 "dataset.return_normals=true", "dataset.sample_pair=false", "augment.rot_z90=false",
                 "augment.random_translation=false", "augment.random_scale=false",
                 "loss.use_barrier=false"]  # fmt: skip
    overrides += [f"dataset.{k}={v}" for k, v in dataset_overrides.items()]
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(Path("configs").resolve())):  # fmt: skip
        cfg = compose(config_name="config", overrides=overrides)
    return build_dataset(cfg, is_train=True)


def precomputed_uids(ds, want=8):
    uids = [u for u in ds.data_list if is_precomputed(ds.data_path / u, u)]
    if len(uids) < want:
        on_disk = sorted(p.name for p in ds.data_path.iterdir() if p.is_dir())
        uids += [u for u in on_disk if u not in uids and is_precomputed(ds.data_path / u, u)]  # fmt: skip
    return uids[:want]


def compare_assets(a, b, uid):
    assert same_topology(a.meta["metadata"], b.meta["metadata"]), (
        f"{uid}: topology differs"
    )
    for key in ("kinematic_distance", "joint_origin", "joint_axis", "theta_min", "theta_max", "joint_class"):  # fmt: skip
        np.testing.assert_allclose(getattr(a, key), getattr(b, key), atol=1e-6, err_msg=f"{uid}: {key}")  # fmt: skip
    assert [l.link_name for l in a.links] == [l.link_name for l in b.links], uid
    for la, lb in zip(a.links, b.links):
        for key in ("vertices", "faces", "face_areas", "face_cdf", "face_normals", "rest_transform", "rest_transform_inv"):  # fmt: skip
            np.testing.assert_allclose(getattr(la, key), getattr(lb, key), atol=1e-5, err_msg=f"{uid}/{la.link_name}: {key}")  # fmt: skip


@pytest.mark.parametrize("group", ["articraft", "partnet"])
def test_live_asset_matches_disk(group):
    ds = build(group, use_precomputed="always")
    uids = precomputed_uids(ds)
    if not uids:
        pytest.skip(f"{group}: no precomputed assets on disk")
    for uid in uids:
        live = asset_from_urdf(ds.data_path / uid, uid, ds.URDF_FILENAME, ds.MESH_DIR)
        compare_assets(live, load_asset(ds.data_path / uid, uid), uid)


def test_full_sample_is_consistent():
    """Both sources give the same shapes, range, unit normals and part masses (different rng streams)."""
    ds_urdf = build("articraft", use_precomputed="never")
    ds_pre = build("articraft", use_precomputed="always")
    uids = precomputed_uids(ds_pre, want=1)
    if not uids:
        pytest.skip("no precomputed articraft assets on disk")
    ds_pre.data_list = ds_urdf.data_list = uids
    s_pre, s_urdf = ds_pre[0], ds_urdf[0]
    for key in ("pc", "part_id", "normals", "twists", "theta", "joint_class"):
        assert s_pre[key].shape == s_urdf[key].shape, key
    pc = s_pre["pc"].numpy()
    assert np.isfinite(pc).all() and np.abs(pc).max() <= 0.9 + 1e-4
    assert np.allclose(np.linalg.norm(s_pre["normals"].numpy(), axis=1), 1.0, atol=1e-4)

    def shares(sample):
        c = np.bincount(sample["part_id"].numpy())
        return np.sort(c[c > 0] / c.sum())[::-1]

    a, b = shares(s_pre), shares(s_urdf)
    assert len(a) == len(b) and np.abs(a - b).max() < 0.05, (a, b)


def test_always_mode_raises_on_missing():
    ds = build("articraft", use_precomputed="always")
    missing = [u for u in ds.data_list if not is_precomputed(ds.data_path / u, u)]
    if not missing:
        pytest.skip("every asset is precomputed")
    with pytest.raises(FileNotFoundError):
        ds.asset(missing[0])
