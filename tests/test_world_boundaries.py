"""decode_world_boundaries: joint axes and per-point range boundaries come back
in world coordinates, undoing the normalization (the joint read by predict_part_joints,
the motion per unit theta from the part's mean twist along that axis)."""

import unittest

import numpy as np

from src.joints import JOINT_PRISMATIC, JOINT_REVOLUTE
from src.inference.joints import decode_world_boundaries


class DecodeWorldBoundariesTest(unittest.TestCase):
    def test_prismatic_boundaries_are_returned_in_world_coordinates(self):
        """A prismatic part's boundaries are the world points shifted by theta along the unit axis."""
        center = np.array([10.0, -3.0, 2.0])
        scale = 2.0
        points_world = np.array([[1.0, 2.0, 3.0], [2.0, 2.0, 3.0]])
        points_normalized = (points_world - center) * scale

        result = decode_world_boundaries(
            points=points_normalized,
            labels=np.array([4, 4]),
            part_ids=np.array([4]),
            part_twists=np.array([[0.0, 0.0, 0.0, 2.0, 0.0, 0.0]]),
            joint_types=np.array([JOINT_PRISMATIC]),
            axis_dir=np.array([[1.0, 0.0, 0.0]]),
            axis_point=points_normalized.mean(axis=0, keepdims=True),
            theta_lower=np.array([-2.0]),
            theta_upper=np.array([3.0]),
            norm_center=center,
            norm_scale=scale,
        )

        self.assertEqual(result["joint_type"][0], JOINT_PRISMATIC)
        np.testing.assert_allclose(result["joint_axis_world"][0], [1.0, 0.0, 0.0])
        np.testing.assert_allclose(
            result["point_boundary_lower_world"], points_world + [-2.0, 0.0, 0.0]
        )
        np.testing.assert_allclose(
            result["point_boundary_upper_world"], points_world + [3.0, 0.0, 0.0]
        )

    def test_revolute_boundaries_rotate_around_world_axis(self):
        """A revolute part's boundaries rotate about the world axis line through the recovered origin."""
        center = np.array([10.0, -3.0, 2.0])
        scale = 2.0
        axis = np.array([0.0, 0.0, 1.0])
        origin_world = np.array([1.0, 2.0, 0.0])
        origin_normalized = (origin_world - center) * scale
        linear_normalized = -np.cross(axis, origin_normalized)
        points_world = np.array([[2.0, 2.0, 0.0], [1.0, 3.0, 0.0]])
        points_normalized = (points_world - center) * scale

        result = decode_world_boundaries(
            points=points_normalized,
            labels=np.array([7, 7]),
            part_ids=np.array([7]),
            part_twists=np.concatenate([axis, linear_normalized])[None],
            joint_types=np.array([JOINT_REVOLUTE]),
            axis_dir=axis[None],
            axis_point=origin_normalized[None],
            theta_lower=np.array([-np.pi / 2.0]),
            theta_upper=np.array([np.pi / 2.0]),
            norm_center=center,
            norm_scale=scale,
        )

        self.assertEqual(result["joint_type"][0], JOINT_REVOLUTE)
        np.testing.assert_allclose(result["joint_axis_world"][0], axis, atol=1e-6)
        np.testing.assert_allclose(
            np.cross(
                result["joint_origin_world"][0] - origin_world,
                axis,
            ),
            np.zeros(3),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            result["point_boundary_lower_world"],
            [[1.0, 1.0, 0.0], [2.0, 2.0, 0.0]],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            result["point_boundary_upper_world"],
            [[1.0, 3.0, 0.0], [0.0, 2.0, 0.0]],
            atol=1e-6,
        )


if __name__ == "__main__":
    unittest.main()
