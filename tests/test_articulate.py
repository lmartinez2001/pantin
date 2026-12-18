"""src/inference/articulate.py: moving parts to a target joint state.

Screw convention shared by the GT twist builder and the predicted-joint readout:
revolute (omega | -omega x q), prismatic (0 | v), fixed (null).
"""

import unittest

import numpy as np

from src.joints import JOINT_FIXED, JOINT_PRISMATIC, JOINT_REVOLUTE
from src.inference.articulate import (
    articulate_by_screw,
    articulate_predicted,
    extents_for_predicted_parts,
    gt_axes_for_predicted_parts,
    gt_part_articulation,
)
from src.screw import rotate_about_line


class RotateAboutLineTest(unittest.TestCase):
    def test_quarter_turn_about_z_through_origin(self):
        points = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 5.0]])
        out = rotate_about_line(points, [0, 0, 0], [0, 0, 1], np.pi / 2)
        np.testing.assert_allclose(out, [[0.0, 1.0, 0.0], [-2.0, 0.0, 5.0]], atol=1e-12)

    def test_points_on_the_axis_do_not_move(self):
        axis_point, axis_dir = np.array([0.3, -0.2, 0.0]), np.array([0.0, 0.0, 1.0])
        on_axis = axis_point + np.outer(np.linspace(-1, 1, 5), axis_dir)
        out = rotate_about_line(on_axis, axis_point, axis_dir, 1.234)
        np.testing.assert_allclose(out, on_axis, atol=1e-12)

    def test_distance_to_the_axis_is_preserved(self):
        rng = np.random.default_rng(0)
        points = rng.normal(size=(50, 3))
        axis_point, axis_dir = np.array([0.1, 0.2, -0.3]), np.array([1.0, 1.0, 0.0])
        k = axis_dir / np.linalg.norm(axis_dir)

        def radius(p):
            rel = p - axis_point
            return np.linalg.norm(rel - np.outer(rel @ k, k), axis=1)

        out = rotate_about_line(points, axis_point, axis_dir, 0.7)
        np.testing.assert_allclose(radius(out), radius(points), atol=1e-12)


class ArticulateByScrewTest(unittest.TestCase):
    """articulate_by_screw applies theta along the screw of each joint type."""

    def test_revolute_screw_recovers_its_own_axis_line(self):
        axis = np.array([0.0, 0.0, 1.0])
        anchor = np.array([2.0, 0.0, 0.0])  # door hinge offset from the origin
        screw = np.concatenate([axis, -np.cross(axis, anchor)])
        # A point on the hinge line must not move...
        on_axis = anchor[None, :] + np.array([[0.0, 0.0, 0.4]])
        out = articulate_by_screw(on_axis, screw, 0.9, JOINT_REVOLUTE)
        np.testing.assert_allclose(out, on_axis, atol=1e-9)
        # ...and a point 1 away swings a quarter turn around it.
        off = anchor[None, :] + np.array([[1.0, 0.0, 0.0]])
        out = articulate_by_screw(off, screw, np.pi / 2, JOINT_REVOLUTE)
        np.testing.assert_allclose(out, [[2.0, 1.0, 0.0]], atol=1e-9)

    def test_prismatic_translates_by_theta_times_v(self):
        screw = np.array([0.0, 0.0, 0.0, 0.5, 0.0, 0.0])  # v carries the scale
        points = np.zeros((3, 3))
        out = articulate_by_screw(points, screw, 2.0, JOINT_PRISMATIC)
        np.testing.assert_allclose(out, np.tile([1.0, 0.0, 0.0], (3, 1)), atol=1e-12)

    def test_fixed_never_moves(self):
        rng = np.random.default_rng(1)
        points = rng.normal(size=(10, 3))
        screw = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        out = articulate_by_screw(points, screw, 3.0, JOINT_FIXED)
        np.testing.assert_allclose(out, points, atol=0)


def two_part_drawer(n=200, seed=5):
    """A fixed body plus one prismatic drawer sliding along +x.

    Returns points (2n, 3), gt (2n,) part ids, twists (2n, 6), theta_max (2n,)
    in world units and joint_class (2n,) long.
    """
    rng = np.random.default_rng(seed)
    body = rng.uniform([-1, -1, -1], [0, 1, 1], (n, 3))
    drawer = rng.uniform([0, -0.5, -0.5], [0.5, 0.5, 0.5], (n, 3))
    points = np.concatenate([body, drawer])
    gt = np.repeat([0, 1], n)
    twists = np.zeros((2 * n, 6))
    twists[n:, 3] = 0.5  # v = 0.5 * x_hat
    theta_max = np.zeros(2 * n)
    theta_max[n:] = 2.0  # world units -> 1.0 normalized
    joint_class = np.zeros(2 * n, dtype=np.int64)
    joint_class[n:] = JOINT_PRISMATIC
    return points, gt, twists, theta_max, joint_class


class GtArticulationTest(unittest.TestCase):
    def setUp(self):
        (
            self.points,
            self.gt,
            self.twists,
            self.theta_max,
            self.joint_class,
        ) = two_part_drawer()

    def test_only_the_actuated_part_moves_and_by_the_right_amount(self):
        out, extents, types = gt_part_articulation(
            self.points, self.gt, self.twists, self.theta_max, self.joint_class
        )
        body, drawer = self.gt == 0, self.gt == 1
        np.testing.assert_allclose(out[body], self.points[body], atol=1e-12)
        shift = out[drawer] - self.points[drawer]
        np.testing.assert_allclose(shift, np.tile([1.0, 0.0, 0.0], (shift.shape[0], 1)))
        self.assertEqual(types[1], JOINT_PRISMATIC)
        self.assertAlmostEqual(extents[1], 1.0)  # theta * ||v||
        self.assertAlmostEqual(extents[0], 0.0)

    def test_perfect_prediction_reproduces_the_gt_articulation(self):
        """A correct segmentation and axis, moved by the GT extent, lands on the GT cloud."""
        out_gt, extents, _ = gt_part_articulation(
            self.points, self.gt, self.twists, self.theta_max, self.joint_class
        )
        joints = {
            "types": np.array([JOINT_FIXED, JOINT_PRISMATIC]),
            "axis_dir": np.array([[0.0, 0, 0], [1.0, 0, 0]]),
            "axis_point": np.zeros((2, 3)),
        }
        pred_extents = extents_for_predicted_parts(self.gt, self.gt, extents, 2)
        out_pred = articulate_predicted(self.points, self.gt, joints, pred_extents)
        np.testing.assert_allclose(out_pred, out_gt, atol=1e-12)

    def test_predicted_part_borrows_its_dominant_gt_extent(self):
        pred = self.gt.copy()
        pred[:20] = 1  # 20 body points wrongly joined to the drawer
        extents = {0: 0.0, 1: 1.0}
        out = extents_for_predicted_parts(self.gt, pred, extents, 2)
        np.testing.assert_allclose(out, [0.0, 1.0])

    def test_revolute_extent_is_the_angle_not_scaled_by_the_screw_norm(self):
        n = 50
        points = np.zeros((n, 3))
        gt = np.zeros(n, dtype=np.int64)
        axis, anchor = np.array([0.0, 0, 1.0]), np.array([1.0, 0, 0])
        twists = np.tile(np.concatenate([axis, -np.cross(axis, anchor)]), (n, 1))
        theta_max = np.full(n, 0.75)
        joint_class = np.full(n, JOINT_REVOLUTE)
        _, extents, types = gt_part_articulation(
            points, gt, twists, theta_max, joint_class
        )
        self.assertEqual(types[0], JOINT_REVOLUTE)
        self.assertAlmostEqual(extents[0], 0.75)


class GtAxesForPredictedPartsTest(unittest.TestCase):
    """gt_axes_for_predicted_parts: the GT-axis oracle for a predicted segmentation."""

    def test_revolute_recovers_the_hinge_line_from_the_screw(self):
        """q_perp = omega x v / ||omega||^2 lies on the hinge line (not at the anchor)."""
        n = 40
        gt = np.zeros(n, dtype=np.int64)
        axis = np.array([0.0, 0.0, 1.0])
        anchor = np.array([2.0, 0.0, 0.5])  # offset ALONG the axis too
        twists = np.tile(np.concatenate([axis, -np.cross(axis, anchor)]), (n, 1))
        joint_class = np.full(n, JOINT_REVOLUTE)

        d, p, t = gt_axes_for_predicted_parts(gt, gt, twists, joint_class, 1)
        self.assertEqual(t[0], JOINT_REVOLUTE)
        np.testing.assert_allclose(d[0], axis, atol=1e-12)
        # Same line: the offset from the anchor is purely along the axis.
        offset = p[0] - anchor
        np.testing.assert_allclose(np.cross(offset, axis), np.zeros(3), atol=1e-12)

    def test_prismatic_gets_a_unit_direction_and_no_point(self):
        n = 10
        gt = np.zeros(n, dtype=np.int64)
        twists = np.tile([0.0, 0, 0, 0.0, 0.5, 0.0], (n, 1))
        joint_class = np.full(n, JOINT_PRISMATIC)
        d, p, t = gt_axes_for_predicted_parts(gt, gt, twists, joint_class, 1)
        self.assertEqual(t[0], JOINT_PRISMATIC)
        np.testing.assert_allclose(d[0], [0.0, 1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(p[0], np.zeros(3), atol=1e-12)

    def test_full_staircase_reproduces_the_gt_articulation(self):
        """GT type + direction + origin + extent reproduces the GT articulated cloud."""
        points, gt, twists, theta_max, joint_class = two_part_drawer()
        out_gt, extents, _ = gt_part_articulation(
            points, gt, twists, theta_max, joint_class
        )
        d, p, t = gt_axes_for_predicted_parts(gt, gt, twists, joint_class, 2)
        joints = {"types": t, "axis_dir": d, "axis_point": p}
        pred_extents = extents_for_predicted_parts(gt, gt, extents, 2)
        out = articulate_predicted(points, gt, joints, pred_extents)
        np.testing.assert_allclose(out, out_gt, atol=1e-12)

    def test_staircase_top_reproduces_gt_for_a_revolute_hinge(self):
        """The recovered axis point gives the same rotation as the original anchor."""
        n = 60
        rng = np.random.default_rng(0)
        points = rng.normal(size=(n, 3))
        gt = np.zeros(n, dtype=np.int64)
        axis = np.array([0.0, 1.0, 0.0])
        anchor = np.array([0.7, -0.3, 1.2])
        twists = np.tile(np.concatenate([axis, -np.cross(axis, anchor)]), (n, 1))
        theta_max = np.full(n, 1.1)
        joint_class = np.full(n, JOINT_REVOLUTE)

        out_gt, extents, _ = gt_part_articulation(
            points, gt, twists, theta_max, joint_class
        )
        d, p, t = gt_axes_for_predicted_parts(gt, gt, twists, joint_class, 1)
        joints = {"types": t, "axis_dir": d, "axis_point": p}
        out = articulate_predicted(
            points, gt, joints, extents_for_predicted_parts(gt, gt, extents, 1)
        )
        np.testing.assert_allclose(out, out_gt, atol=1e-9)


class TwoCloudMetricTest(unittest.TestCase):
    def test_identical_clouds_and_labels_score_perfectly(self):
        from src.eval.partseg_metrics import part_metrics, part_metrics_two_clouds

        rng = np.random.default_rng(3)
        points = rng.normal(size=(300, 3))
        labels = np.repeat([0, 1, 2], 100)
        same = part_metrics_two_clouds(points, labels, points, labels, 256, rng)
        self.assertAlmostEqual(same["giou"], 1.0, places=6)
        self.assertAlmostEqual(same["miou"], 1.0, places=6)
        # and it agrees with the single-cloud estimator on the same input
        one = part_metrics(points, labels, labels, 256, np.random.default_rng(3))
        self.assertAlmostEqual(same["giou"], one["giou"], places=6)

    def test_particulate_frame_rescales_pc_and_penalty(self):
        from src.eval.partseg_metrics import (
            PARTICULATE_PC_PENALTY,
            PARTICULATE_SCALE,
            part_metrics,
        )

        rng = np.random.default_rng(5)
        points = rng.uniform(-0.9, 0.9, size=(300, 3))
        gt = np.repeat([0, 1, 2], 100)
        pred = gt.copy()
        pred[:50] = 1  # half of part 0 mislabelled: every part still matched
        ours = part_metrics(points, gt, pred, 4096, np.random.default_rng(0))
        theirs = part_metrics(
            points, gt, pred, 4096, np.random.default_rng(0), particulate=True
        )
        # Box ratios are scale-free; squared distances scale with the frame.
        self.assertAlmostEqual(ours["giou"], theirs["giou"], places=9)
        self.assertAlmostEqual(ours["miou"], theirs["miou"], places=9)
        self.assertAlmostEqual(
            theirs["pc"], ours["pc"] * PARTICULATE_SCALE**2, places=9
        )
        # A GT part absent from the prediction: matched terms are exactly zero
        # (identical point sets), so PC = 0.5 * (0 / 2 + sqrt(3) / 3).
        from src.eval.partseg_metrics import part_metrics_two_clouds

        keep = gt < 2
        t2 = part_metrics_two_clouds(
            points[keep],
            gt[keep],
            points,
            gt,
            4096,
            np.random.default_rng(0),
            particulate=True,
        )
        self.assertEqual(
            (t2["n_pred_parts"], t2["n_gt_parts"], t2["n_matched"]), (2, 3, 2)
        )
        self.assertAlmostEqual(t2["pc"], 0.5 * PARTICULATE_PC_PENALTY / 3, places=9)

    def test_translating_one_part_away_costs_giou(self):
        from src.eval.partseg_metrics import part_metrics_two_clouds

        rng = np.random.default_rng(4)
        points = rng.normal(size=(200, 3))
        labels = np.repeat([0, 1], 100)
        moved = points.copy()
        moved[labels == 1] += np.array([50.0, 0.0, 0.0])
        out = part_metrics_two_clouds(moved, labels, points, labels, 256, rng)
        self.assertLess(out["giou"], 0.5)


if __name__ == "__main__":
    unittest.main()
