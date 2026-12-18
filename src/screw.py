"""Screw-twist reduction-point transport, in torch or numpy.

ORIGIN-reduced (omega, v), v = m(0) in the normalized object frame,
vs POINT-reduced (omega, m(x)), m(x) = v + omega ^ x. Twists
are (..., 6), points (..., 3).
"""

import numpy as np
import torch


def _cross(a, b):
    if isinstance(a, torch.Tensor):
        return torch.cross(a, b, dim=-1)
    return np.cross(a, b)


def _cat(parts):
    if isinstance(parts[0], torch.Tensor):
        return torch.cat(parts, dim=-1)
    return np.concatenate(parts, axis=-1).astype(np.float32)


def rodrigues(points, k, angle):
    """Rotate points (M, 3) float64 by `angle` about the unit direction k (3,) through the origin -> (M, 3)."""
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    return (
        points * cos_a
        + np.cross(k, points) * sin_a
        + k[None, :] * (points @ k)[:, None] * (1.0 - cos_a)
    )


def rotate_about_line(points, axis_point, axis_dir, angle):
    """Rotate points (M, 3) by `angle` about the line (axis_point, axis_dir) -> (M, 3) float64."""
    axis_dir = np.asarray(axis_dir, dtype=np.float64)
    norm = float(np.linalg.norm(axis_dir))
    if norm < 1e-12 or abs(float(angle)) < 1e-12:
        return np.asarray(points, dtype=np.float64).copy()
    axis_point = np.asarray(axis_point, dtype=np.float64)
    rel = np.asarray(points, dtype=np.float64) - axis_point
    return rodrigues(rel, axis_dir / norm, float(angle)) + axis_point


def moment_at_points(twists, points, reduction_point=None):
    """Varignon transport m(x) = m(A) + omega ^ (x - x_A); twists (..., 6) is
    (omega | m(A)), reduction_point x_A (..., 3) or None for the origin."""
    omega = twists[..., :3]
    m_a = twists[..., 3:]
    offset = points if reduction_point is None else points - reduction_point
    m = m_a + _cross(omega, offset)
    return _cat([omega, m])


def origin_from_moment(twists_moment, points, reduction_point=None):
    """Exact inverse of moment_at_points: m(A) = m(x) - omega ^ (x - x_A)."""
    omega = twists_moment[..., :3]
    m = twists_moment[..., 3:]
    offset = points if reduction_point is None else points - reduction_point
    v = m - _cross(omega, offset)
    return _cat([omega, v])


def point_reductions(twists, points):
    """Origin-reduced twists (N, 6) at points (N, 3) -> (omega (N, 3), moment at each point m(x) (N, 3)) float32."""
    twists = np.asarray(twists, dtype=np.float32)
    points = np.asarray(points, dtype=np.float32)
    moment = moment_at_points(twists, points)
    return twists[:, :3], moment[:, 3:]


def fit_screw(points, omega, moment):
    """Least-squares constant origin-reduced screw [omega | v] (6,) float32 for
    points (M, 3) with point-reduced omega, moment (M, 3).

    Minimizes the point-reduced residual scored by ``screw_residuals``
    (eliminating v leaves a 3x3 normal equation, N I + PSD, always
    invertible); the mean of origin-reduced twists would minimize a different
    residual and break the energy's monotonicity.
    """
    points = np.asarray(points, dtype=np.float64)
    omega = np.asarray(omega, dtype=np.float64)
    moment = np.asarray(moment, dtype=np.float64)
    n = points.shape[0]

    x_bar = points.mean(axis=0)
    c_bar = moment.mean(axis=0)
    dx = points - x_bar
    dc = moment - c_bar

    sq = np.einsum("ij,ij->i", dx, dx)
    a = n * np.eye(3) + sq.sum() * np.eye(3) - dx.T @ dx
    b = omega.sum(axis=0) + np.cross(dx, dc).sum(axis=0)
    w = np.linalg.solve(a, b)
    v = c_bar + np.cross(x_bar, w)
    return np.concatenate([w, v]).astype(np.float32)


def screw_residuals(points, omega, moment, models):
    """Squared residual of every point against every origin-reduced screw in
    models (K, 6), evaluated at the query point -> (N, K) float64."""
    models = np.asarray(models, dtype=np.float32)
    out = np.empty((points.shape[0], models.shape[0]), dtype=np.float64)
    for j, model in enumerate(models):  # K is the part count: a few
        d_ang = omega - model[:3]
        d_lin = model[3:] + np.cross(model[:3], points) - moment
        out[:, j] = np.einsum("ij,ij->i", d_ang, d_ang) + np.einsum(
            "ij,ij->i", d_lin, d_lin
        )
    return out
