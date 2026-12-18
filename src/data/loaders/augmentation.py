"""Geometric normalization and train-time similarity augmentations for URDF point clouds."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.data.urdf_asset import unit_rows
from src.joints import JOINT_PRISMATIC, NORMALIZE_PADDING


def normalize_bbox(
    points: np.ndarray, padding: float = NORMALIZE_PADDING
) -> tuple[np.ndarray, float]:
    """Compute `(center (3,), scale)` mapping `points` `(N, 3)` to longest extent `2 * padding`."""
    bbmin = points.min(axis=0)
    bbmax = points.max(axis=0)
    center = (bbmin + bbmax) * 0.5
    extent = float((bbmax - bbmin).max())
    scale = 1.0 if extent < 1e-12 else 2.0 * padding / extent
    return center, scale


def random_euler_rotation(rng: np.random.Generator, max_deg: float) -> np.ndarray:
    """Sample a `(3, 3)` float64 Euler rotation `Rz @ Ry @ Rx` with angles in `[-max_deg, max_deg]`."""
    if max_deg <= 0.0:
        return np.eye(3)
    ax, ay, az = rng.uniform(-np.radians(max_deg), np.radians(max_deg), size=3)
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def random_z90(rng: np.random.Generator) -> np.ndarray:
    """Sample an exact `(3, 3)` float64 quarter-turn rotation about the z-axis."""
    k = int(rng.integers(0, 4))
    c, s = round(np.cos(k * np.pi / 2)), round(np.sin(k * np.pi / 2))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def scale_jitter(rng: np.random.Generator, sigma: float, clip_sigma: float) -> float:
    """Sample a truncated Gaussian scale factor `N(1, sigma)` within `+-clip_sigma * sigma`."""
    if sigma <= 0.0:
        return 1.0
    lo = max(1.0 - clip_sigma * sigma, 1e-3)
    hi = 1.0 + clip_sigma * sigma
    scale = 1.0
    for _ in range(32):
        scale = 1.0 + float(rng.normal(0.0, sigma))
        if lo <= scale <= hi:
            return scale
    return float(np.clip(scale, lo, hi))


def draw_similarity(
    rng: np.random.Generator,
    *,
    global_se3: bool,
    rot_z90: bool,
    rot_max_deg: float,
    trans_max: float,
    random_translation: bool,
    translation_std: float,
    random_scale: bool,
    scale_std: float,
    scale_clip_sigma: float,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Draw `(R (3, 3), scale_jitter, translation (3,))` preserving canonical RNG draw order."""
    if global_se3:
        rot = random_euler_rotation(rng, rot_max_deg)
    elif rot_z90:
        rot = random_z90(rng)
    else:
        rot = np.eye(3)

    jitter = scale_jitter(rng, scale_std, scale_clip_sigma) if random_scale else 1.0
    headroom = max(1.0 - NORMALIZE_PADDING * jitter, 0.0)
    if random_translation:
        trans = np.clip(rng.normal(0.0, translation_std, size=3), -headroom, headroom)
    elif global_se3:
        cap = min(trans_max, headroom)
        trans = rng.uniform(-cap, cap, size=3)
    else:
        trans = np.zeros(3)
    return rot, jitter, trans


def apply_similarity(
    points: np.ndarray,
    normals: np.ndarray | None,
    metadata: dict[str, Any] | None,
    rot: np.ndarray,
    jitter: float,
    trans: np.ndarray,
    *,
    global_se3: bool,
) -> tuple[
    np.ndarray, np.ndarray | None, dict[str, Any] | None, np.ndarray, np.ndarray, float
]:
    """Apply `y = s * R @ x + T` to points, normals, and origin-reduced link twists."""
    pts = points.astype(np.float64) @ rot.T
    scale, translation = 1.0, np.zeros(3)
    if global_se3:
        center, scale = normalize_bbox(pts)
        pts = (pts - center) * scale
        translation = -scale * center
    pts = pts * jitter + trans
    scale = scale * jitter
    translation = translation * jitter + trans

    out_normals = (
        unit_rows(normals.astype(np.float64) @ rot.T) if normals is not None else None
    )
    out_meta = metadata
    if metadata is not None:
        out_meta = dict(metadata)
        twists = np.asarray(metadata["link_twists"], dtype=np.float64)
        omega = twists[:, :3] @ rot.T
        linear = scale * (twists[:, 3:] @ rot.T) + np.cross(translation, omega)
        out_meta["link_twists"] = np.concatenate([omega, linear], axis=1).astype(
            np.float32
        )
        joint_scale = np.array(metadata["link_joint_scale"], dtype=np.float32)
        joint_scale[np.asarray(metadata["link_joint_class"]) == JOINT_PRISMATIC] /= (
            scale
        )
        out_meta["link_joint_scale"] = joint_scale
    return pts.astype(np.float32), out_normals, out_meta, rot, translation, scale


def relative_pose_affine(
    w_a: np.ndarray,
    w_b: np.ndarray,
    s_a: float,
    c_a: np.ndarray,
    s_b: float,
    c_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-link affine `(lin (L, 3, 3), off (L, 3), rot (L, 3, 3))` from normalized pose A to B."""
    rel = w_b @ np.linalg.inv(w_a)
    rot = rel[:, :3, :3]
    return (s_b / s_a) * rot, s_b * (rot @ c_a + rel[:, :3, 3] - c_b), rot
