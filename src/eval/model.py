"""Evaluation point-cloud perturbations plus re-exports of `src.model.inference`."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from src.model.inference import (
    build_from_checkpoint,
    checkpoint_cfg,
    checkpoint_identity,
    compose_cfg,
    encode,
    encode_batch,
    encode_sample,
    git_commit,
    gt_part_count,
    load_model,
    load_partfield,
    read_planes,
    resolve_checkpoint,
    sample_vertex_features,
)

__all__ = [
    "POINT_KEYS",
    "build_from_checkpoint",
    "checkpoint_cfg",
    "checkpoint_identity",
    "compose_cfg",
    "encode",
    "encode_batch",
    "encode_sample",
    "git_commit",
    "gt_part_count",
    "load_model",
    "load_partfield",
    "pca_normals",
    "perturb",
    "read_planes",
    "resolve_checkpoint",
    "sample_vertex_features",
    "subsample",
    "visible_points",
]

POINT_KEYS: tuple[str, ...] = (
    "pc",
    "part_id",
    "normals",
    "twists",
    "joint_class",
    "point_face_index",
    "theta",
    "theta_max",
    "theta_min",
    "joint_scale",
)


def subsample(sample: dict[str, Any], n_points: int, seed: int) -> dict[str, Any]:
    """Subsample every per-point tensor in `sample` consistently to `n_points` (`0` keeps all)."""
    total = sample["pc"].shape[0]
    if n_points <= 0 or total <= n_points:
        return sample
    idx = np.sort(np.random.default_rng(seed).choice(total, n_points, replace=False))
    out = dict(sample)
    for key in POINT_KEYS:
        if key in sample:
            out[key] = sample[key][idx]
    return out


def visible_points(
    points: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    camera: np.ndarray,
    eps: float,
) -> np.ndarray:
    """Return a boolean mask `(N,)` of points visible from `camera` against mesh `(vertices, faces)`."""
    import trimesh

    mesh = trimesh.Trimesh(
        np.asarray(vertices, np.float64), np.asarray(faces), process=False
    )
    delta = np.asarray(points, np.float64) - camera  # (N, 3)
    dist = np.linalg.norm(delta, axis=1)
    loc, ray, _ = mesh.ray.intersects_location(
        np.broadcast_to(camera, delta.shape),
        delta / np.maximum(dist[:, None], 1e-12),
        multiple_hits=False,
    )
    first = np.full(len(delta), np.inf)
    first[ray] = np.linalg.norm(loc - camera, axis=1)
    return first >= dist - eps


def pca_normals(points: np.ndarray, like: np.ndarray, k: int = 16) -> np.ndarray:
    """Estimate unit normals `(N, 3)` by local kNN PCA oriented consistently with `like`."""
    from scipy.spatial import cKDTree

    neighbors = points[cKDTree(points).query(points, k=k)[1]]  # (N, k, 3)
    centered = neighbors - neighbors.mean(1, keepdims=True)
    normals = np.linalg.eigh(np.einsum("nki,nkj->nij", centered, centered))[1][
        :, :, 0
    ]  # (N, 3)
    return normals * np.where((normals * like).sum(1, keepdims=True) < 0, -1.0, 1.0)


def perturb(
    sample: dict[str, Any],
    noise: float,
    view: int,
    seed: int,
    n_views: int = 1,
    noise_normals: str = "pca",
    normal_k: int = 64,
) -> dict[str, Any]:
    """Apply partial-view occlusion and/or Gaussian coordinate noise to an evaluation sample."""
    if noise < 0:
        raise ValueError(f"noise must be >= 0, got {noise}")
    if view < 0 or n_views < 1:
        raise ValueError(f"view must be >= 0 and n_views >= 1, got {view}, {n_views}")
    if noise_normals not in ("pca", "keep"):
        raise ValueError(
            f"noise_normals must be 'pca' or 'keep', got {noise_normals!r}"
        )

    out = dict(sample)
    pts = sample["pc"].numpy().astype(np.float64)
    lo, hi = pts.min(0), pts.max(0)
    diag = float(np.linalg.norm(hi - lo))
    if view > 0:
        az0 = np.random.default_rng([view, seed]).uniform(0, 2 * np.pi)
        seen = np.zeros(len(pts), dtype=bool)
        for cam_idx in range(n_views):
            az = az0 + 2 * np.pi * cam_idx / n_views
            el = np.deg2rad(25.0 if n_views == 1 else (15.0, 50.0)[cam_idx % 2])
            cam = (lo + hi) / 2 + 2.5 * diag * np.array(
                [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
            )
            seen |= visible_points(
                pts,
                sample["mesh_vertices"].numpy(),
                sample["mesh_faces"].numpy(),
                cam,
                2e-3 * diag,
            )
        keep = np.flatnonzero(seen)
        for key in POINT_KEYS:
            if key in sample:
                out[key] = sample[key][keep]
        pts = pts[keep]
    if noise > 0:
        pts = pts + np.random.default_rng([7, seed]).normal(
            0.0, noise * diag, pts.shape
        )
        out["pc"] = torch.from_numpy(pts).to(sample["pc"].dtype)
        if noise_normals == "pca":
            est = pca_normals(pts, out["normals"].numpy().astype(np.float64), normal_k)
            out["normals"] = torch.from_numpy(est).to(sample["normals"].dtype)
    return out
