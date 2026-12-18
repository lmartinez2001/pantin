"""src/data/urdf_asset.py refuses degenerate data instead of patching it: a zero axis on a movable joint and a
zero-area mesh raise at build time (so a precompute fails on the asset rather than caching a zero screw)."""

import numpy as np
import pytest
import trimesh

from src.data.urdf_asset import asset_from_urdf, face_cdf

URDF = """<robot name="r">
  <link name="base"><visual><geometry><mesh filename="box.obj"/></geometry></visual></link>
  <link name="lid"><visual><geometry><mesh filename="box.obj"/></geometry></visual></link>
  <joint name="hinge" type="revolute">
    <parent link="base"/><child link="lid"/><axis xyz="{axis}"/><limit lower="0" upper="1.5"/>
  </joint>
</robot>
"""


def write_asset(tmp_path, axis):
    trimesh.creation.box(extents=(1, 1, 1)).export(tmp_path / "box.obj")
    (tmp_path / "model.urdf").write_text(URDF.format(axis=axis))
    return tmp_path


def test_zero_axis_on_a_movable_joint_raises(tmp_path):
    with pytest.raises(ValueError, match="zero axis"):
        asset_from_urdf(write_asset(tmp_path, "0 0 0"), "u", "model.urdf", "")


def test_unnormalized_axis_is_normalized(tmp_path):
    asset = asset_from_urdf(write_asset(tmp_path, "0 0 2"), "u", "model.urdf", "")
    lid = asset.meta["metadata"]["all_link_names"].index("lid")
    assert np.allclose(asset.joint_axis[lid], (0, 0, 1))


def test_zero_area_mesh_raises():
    flat = np.zeros((3, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="zero-area"):
        face_cdf(flat, np.array([[0, 1, 2]]))
