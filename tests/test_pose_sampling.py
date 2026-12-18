"""URDFDataset._joint_value: eval_pose pins, train_pose_dist shapes the train draw only."""

import types
import unittest

import numpy as np

import torch

from src.data.loaders.base import URDFDataset
from src.model.model_trainer import neg_counts, ramp


def _ds(
    dist="uniform", a=0.5, b=0.5, is_train=True, eval_pose="random", seed=0, frac=None
):
    """A stub carrying only the attributes _joint_value reads."""
    d = types.SimpleNamespace()
    d.rng = np.random.default_rng(seed)
    d.eval_pose = eval_pose
    d.pose_dist = dist if is_train else "uniform"
    d.pose_beta = (a, b)
    d.pose_frac = None if frac is None else torch.tensor(frac)
    d._joint_value = types.MethodType(URDFDataset._joint_value, d)
    return d


def _draw(d, lo, hi, n, bounded=True):
    return np.array([d._joint_value(lo, hi, bounded) for _ in range(n)])


class JointValueTest(unittest.TestCase):
    def test_uniform_is_the_default_and_stays_in_range(self):
        v = _draw(_ds("uniform"), -1.0, 3.0, 4000)
        self.assertTrue(((v >= -1.0) & (v <= 3.0)).all())
        self.assertAlmostEqual(v.mean(), 1.0, delta=0.1)

    def test_beta_half_half_is_U_shaped(self):
        """Beta(0.5, 0.5) oversamples both ends and keeps mass in the middle."""
        v = _draw(_ds("beta", 0.5, 0.5), 0.0, 1.0, 8000)
        self.assertTrue(((v >= 0.0) & (v <= 1.0)).all())
        near_ends = float(((v < 0.1) | (v > 0.9)).mean())
        middle = float(((v > 0.4) & (v < 0.6)).mean())
        # Beta(.5,.5): P(ends) = 2*(2/pi)*arcsin(sqrt(.1)) ~ 0.41, P(mid) ~ 0.13
        self.assertGreater(near_ends, 0.30)
        self.assertGreater(middle, 0.05)
        self.assertGreater(near_ends, 2 * middle)

    def test_beta_one_one_reproduces_uniform(self):
        u = _draw(_ds("uniform", seed=7), 0.0, 1.0, 3000)
        b = _draw(_ds("beta", 1.0, 1.0, seed=7), 0.0, 1.0, 3000)
        self.assertAlmostEqual(u.mean(), b.mean(), delta=0.03)
        self.assertAlmostEqual(u.std(), b.std(), delta=0.03)

    def test_continuous_joints_stay_uniform_under_beta(self):
        """bounded=False (continuous joints) ignores the Beta shape."""
        v = _draw(_ds("beta", 0.5, 0.5), -np.pi, np.pi, 4000, bounded=False)
        self.assertLess(float((np.abs(v) > 0.9 * np.pi).mean()), 0.25)  # ~0.10 uniform

    def test_rest_and_min_pin_every_draw(self):
        """rest is theta = 0 (also outside the limits and on continuous joints); min is the lower stop."""
        d = _ds("rest")
        self.assertEqual(d._joint_value(0.5, 1.5, True), 0.0)
        self.assertEqual(d._joint_value(-np.pi, np.pi, False), 0.0)
        d = _ds("min")
        self.assertEqual(d._joint_value(0.5, 1.5, True), 0.5)
        self.assertEqual(d._joint_value(-np.pi, np.pi, False), -np.pi)

    def test_train_dist_is_train_only(self):
        """Val ignores train_pose_dist (rest and beta both become uniform)."""
        v = _draw(_ds("rest", is_train=False), 0.0, 1.0, 2000)
        self.assertGreater(v.std(), 0.1)
        v = _draw(_ds("beta", 0.5, 0.5, is_train=False), 0.0, 1.0, 4000)
        self.assertLess(float(((v < 0.1) | (v > 0.9)).mean()), 0.30)

    def test_eval_pose_pins_both_splits(self):
        for is_train in (True, False):
            self.assertEqual(_ds("beta", is_train=is_train, eval_pose="max")._joint_value(0.5, 1.5, True), 1.5)  # fmt: skip
            self.assertEqual(_ds("beta", is_train=is_train, eval_pose="min")._joint_value(0.5, 1.5, True), 0.5)  # fmt: skip
            self.assertEqual(_ds("beta", is_train=is_train, eval_pose="zero")._joint_value(0.5, 1.5, True), 0.0)  # fmt: skip

    def test_pose_curriculum_shrinks_bounded_joints_only(self):
        """f = 0.25 keeps a bounded joint's normalized coordinate in [0, 0.25], for beta and uniform."""
        for dist in ("beta", "uniform"):
            v = _draw(_ds(dist, frac=0.25), 1.0, 3.0, 4000)
            self.assertTrue(((v >= 1.0) & (v <= 1.5)).all())
            self.assertGreater(v.max(), 1.45)
        v = _draw(_ds("uniform", frac=0.25), -np.pi, np.pi, 4000, bounded=False)
        self.assertGreater(v.max(), 2.0)
        # f = 1 draws exactly what no curriculum draws (same stream)
        np.testing.assert_array_equal(
            _draw(_ds("beta", frac=1.0), 0.0, 2.0, 100),
            _draw(_ds("beta"), 0.0, 2.0, 100),
        )


class CurriculumScheduleTest(unittest.TestCase):
    def test_ramp_and_neg_counts(self):
        self.assertEqual(ramp(0.25, 1.0, 0, 50), 0.25)
        self.assertEqual(ramp(0.25, 1.0, 25, 50), 0.625)
        self.assertEqual(ramp(0.25, 1.0, 80, 50), 1.0)
        self.assertEqual(ramp(0.25, 1.0, 0, 0), 1.0)
        cfg = {
            "n_neg_random": 128,
            "n_neg_random_start": 256,
            "n_neg_hard_pc": 0,
            "n_neg_hard_pc_start": 128,
            "n_neg_feat_pc": 128,
            "n_neg_feat_pc_start": 0,
            "n_neg_adj_pc": 0,
            "n_neg_adj_pc_start": None,
        }
        cfg = _Sub(neg_curriculum_epochs=50, **cfg)
        get = lambda e: neg_counts(cfg, e)  # noqa: E731
        self.assertEqual(
            get(0),
            {
                "n_neg_random": 256,
                "n_neg_hard_pc": 128,
                "n_neg_feat_pc": 0,
                "n_neg_adj_pc": 0,
            },
        )
        self.assertEqual(
            get(25),
            {
                "n_neg_random": 192,
                "n_neg_hard_pc": 64,
                "n_neg_feat_pc": 64,
                "n_neg_adj_pc": 0,
            },
        )
        self.assertEqual(
            get(60),
            {
                "n_neg_random": 128,
                "n_neg_hard_pc": 0,
                "n_neg_feat_pc": 128,
                "n_neg_adj_pc": 0,
            },
        )


class _Sub(dict):
    """A dict with attribute access, like the DictConfig neg_counts reads."""

    __getattr__ = dict.__getitem__


if __name__ == "__main__":
    unittest.main()
