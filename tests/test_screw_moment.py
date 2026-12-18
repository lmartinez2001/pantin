"""src/screw (moment_at_points, origin_from_moment) and the Varignon residual
in src/losses, on analytic screws.

Conventions under test, in the normalized frame: revolute omega = unit axis a,
v = -a ^ q for q on the axis, so m(x) = a ^ (x - q); prismatic omega = 0 with
m(x) constant (a couple); fixed is the null screw. Varignon transport within a
part: m(B) = m(A) + omega ^ (B - A).
"""

import numpy as np
import torch

from src.losses.varignon import calc_varignon_residual
from src.screw import moment_at_points, origin_from_moment


def _revolute_screw(axis, q):
    """Origin-reduced (6,) float32 (omega, v) of a unit-rate revolute joint through q."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    q = np.asarray(q, dtype=np.float64)
    return np.concatenate([a, -np.cross(a, q)]).astype(np.float32)


def _dist_to_axis(x, axis, q):
    """Distance from point x (3,) to the line through q along axis."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    d = np.asarray(x, dtype=np.float64) - q
    return np.linalg.norm(d - (d @ a) * a)


def test_revolute_moment_vanishes_on_axis_and_equals_distance_off_axis():
    """|m(x)| == dist(x, axis), m == 0 on the axis, and m is orthogonal to the axis."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        axis = rng.normal(size=3)
        q = rng.uniform(-1, 1, size=3)
        tw = _revolute_screw(axis, q)[None, :]  # (1, 6)

        # Points ON the axis line q + t*a: moment must be exactly zero.
        a = axis / np.linalg.norm(axis)
        for t in (-1.3, 0.0, 0.7):
            x = (q + t * a).astype(np.float32)[None, :]
            m = moment_at_points(tw, x)[0, 3:]
            assert np.linalg.norm(m) < 1e-5

        x = rng.uniform(-1, 1, size=3).astype(np.float32)[None, :]
        m = moment_at_points(tw, x)[0, 3:]
        assert np.isclose(np.linalg.norm(m), _dist_to_axis(x[0], axis, q), atol=1e-5)
        assert abs(float(m @ a)) < 1e-5


def test_prismatic_is_a_couple_and_fixed_is_null():
    """A prismatic moment is the same at every reduction point; the null screw stays null."""
    direction = np.array([0.3, -0.4, 0.5], dtype=np.float32)
    tw = np.concatenate([np.zeros(3, np.float32), direction])[None, :]
    pts = np.random.default_rng(1).uniform(-1, 1, (5, 3)).astype(np.float32)
    m = moment_at_points(np.repeat(tw, 5, axis=0), pts)
    assert np.allclose(m[:, 3:], direction, atol=1e-6)
    assert np.allclose(m[:, :3], 0.0)
    z = moment_at_points(np.zeros((5, 6), np.float32), pts)
    assert np.allclose(z, 0.0)


def test_reduction_round_trip_exact():
    """origin -> point -> origin reduction is exact, in numpy and torch."""
    rng = np.random.default_rng(2)
    tw = rng.normal(size=(64, 6)).astype(np.float32)
    pts = rng.uniform(-1, 1, (64, 3)).astype(np.float32)
    back = origin_from_moment(moment_at_points(tw, pts), pts)
    assert np.allclose(back, tw, atol=1e-5)
    # Torch path too (the trainer uses torch tensors).
    tw_t, pts_t = torch.from_numpy(tw), torch.from_numpy(pts)
    back_t = origin_from_moment(moment_at_points(tw_t, pts_t), pts_t)
    assert torch.allclose(back_t, tw_t, atol=1e-5)


def test_explicit_reduction_point_argument():
    """Reducing via an intermediate point A equals reducing from the origin; None means the origin."""
    rng = np.random.default_rng(8)
    tw = rng.normal(size=(32, 6)).astype(np.float32)  # (omega, v) at origin
    pts = rng.uniform(-1, 1, (32, 3)).astype(np.float32)
    A = rng.uniform(-1, 1, 3).astype(np.float32)

    # Screw reduced at A, then transported A -> x with the explicit argument.
    tw_at_A = moment_at_points(tw, np.broadcast_to(A, (32, 3)).copy())
    via_A = moment_at_points(tw_at_A, pts, reduction_point=A)
    direct = moment_at_points(tw, pts)
    assert np.allclose(via_A, direct, atol=1e-5)

    # And the generalized inverse returns to A exactly.
    back_at_A = origin_from_moment(direct, pts, reduction_point=A)
    assert np.allclose(back_at_A, tw_at_A, atol=1e-5)

    # Torch path with broadcasting (single (3,) reduction point).
    tw_t, pts_t = torch.from_numpy(tw), torch.from_numpy(pts)
    A_t = torch.from_numpy(A)
    tw_at_A_t = moment_at_points(tw_t, A_t.expand(32, 3).clone())
    via_A_t = moment_at_points(tw_at_A_t, pts_t, reduction_point=A_t)
    assert torch.allclose(via_A_t, moment_at_points(tw_t, pts_t), atol=1e-5)


def test_varignon_identity_on_ground_truth():
    """m(B) - m(A) == omega x (B - A) for random pairs of a GT moment field."""
    rng = np.random.default_rng(3)
    axis, q = rng.normal(size=3), rng.uniform(-1, 1, size=3)
    tw = _revolute_screw(axis, q)
    pts = rng.uniform(-1, 1, (128, 3)).astype(np.float32)
    m = moment_at_points(np.repeat(tw[None, :], 128, axis=0), pts)
    omega, mom = m[:, :3], m[:, 3:]
    for _ in range(200):
        i, j = rng.integers(0, 128, size=2)
        r = mom[j] - mom[i] - np.cross(omega[i], pts[j] - pts[i])
        assert np.linalg.norm(r) < 1e-5


def test_moment_matches_finite_difference_displacement():
    """m(x) equals the finite-difference velocity of an analytic rotation about the axis."""
    rng = np.random.default_rng(4)
    axis = rng.normal(size=3)
    a = axis / np.linalg.norm(axis)
    q = rng.uniform(-0.5, 0.5, size=3)
    tw = _revolute_screw(a, q)
    pts = rng.uniform(-1, 1, (256, 3))
    eps = 1e-4

    # Rodrigues rotation of the points about the axis (q, a) by angle ang,
    # with the axis-parallel component kept invariant.
    def rotate_exact(p, ang):
        d = p - q
        par = (d @ a)[:, None] * a[None, :]
        perp = d - par
        return q + par + perp * np.cos(ang) + np.cross(a, perp) * np.sin(ang)

    displaced = rotate_exact(pts, eps)
    fd = (displaced - pts) / eps  # numerical velocity at unit rate
    m = moment_at_points(
        np.repeat(tw[None, :], len(pts), axis=0).astype(np.float32),
        pts.astype(np.float32),
    )[:, 3:]
    assert np.allclose(fd, m, atol=1e-3)


def _origin(moments, pts):
    """Point-reduced (1, n, 6) -> origin-reduced, the form calc_varignon_residual takes."""
    return origin_from_moment(moments.reshape(-1, 6), pts.reshape(-1, 3)).reshape(
        moments.shape
    )


def _two_part_batch(seed=5, n=256):
    """One cloud, two parts with different revolute screws and their GT moment field.

    Returns moments (1, n, 6) point-reduced, pts (1, n, 3), part_ids (1, n) long.
    """
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-1, 1, (1, n, 3)).astype(np.float32)
    part_ids = torch.from_numpy((rng.uniform(size=(1, n)) > 0.5).astype(np.int64))
    tw0 = _revolute_screw(rng.normal(size=3), rng.uniform(-1, 1, 3))
    tw1 = _revolute_screw(rng.normal(size=3), rng.uniform(-1, 1, 3))
    tw = np.where(part_ids.numpy()[..., None] == 0, tw0, tw1).astype(np.float32)
    moments = moment_at_points(tw.reshape(-1, 6), pts.reshape(-1, 3)).reshape(1, n, 6)
    return torch.from_numpy(moments), torch.from_numpy(pts), part_ids


def test_varignon_residual_zero_on_ground_truth_positive_on_noise():
    """The residual is zero on a GT moment field and positive once noise is added."""
    torch.manual_seed(0)
    moments, pts, part_ids = _two_part_batch()
    clean = calc_varignon_residual(_origin(moments, pts), pts, part_ids)
    assert float(clean) < 1e-9
    noisy = calc_varignon_residual(
        _origin(moments + 0.1 * torch.randn_like(moments), pts), pts, part_ids
    )
    assert float(noisy) > 1e-4


def test_varignon_residual_ignores_cross_part_disagreement():
    """Cross-part pairs are masked: two different screws still give a zero residual."""
    moments, pts, part_ids = _two_part_batch(seed=6)
    assert float(calc_varignon_residual(_origin(moments, pts), pts, part_ids)) < 1e-9
    # A part-blind mask would see this cross-part pair as a violation.
    ids = part_ids[0]
    i = int(torch.nonzero(ids == 0)[0])
    j = int(torch.nonzero(ids == 1)[0])
    r = (
        moments[0, j, 3:]
        - moments[0, i, 3:]
        - torch.cross(moments[0, i, :3], pts[0, j] - pts[0, i], dim=-1)
    )
    assert float(r.norm()) > 1e-3


def test_varignon_residual_couples_reduce_to_moment_equality():
    """For a couple (omega = 0) the residual is exactly m_B - m_A."""
    n = 64
    pts = torch.rand(1, n, 3) * 2 - 1
    part_ids = torch.zeros(1, n, dtype=torch.long)
    m = torch.zeros(1, n, 6)
    m[..., 3:] = torch.tensor([0.2, 0.0, -0.1])
    assert float(calc_varignon_residual(_origin(m, pts), pts, part_ids)) < 1e-9
    m_bad = m.clone()
    m_bad[0, 0, 3:] += 0.5
    assert float(calc_varignon_residual(_origin(m_bad, pts), pts, part_ids)) > 0.0
