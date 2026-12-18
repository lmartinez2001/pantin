"""Surface point sampling, mesh concatenation, and contrastive triplet sampling for URDF assets."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch


def point_counts_by_area(areas: Sequence[float], total_points: int) -> np.ndarray:
    """Allocate `total_points` across links proportionally to surface area (>= 1 per link)."""
    arr = np.asarray(areas, dtype=np.float64)
    counts = np.maximum(np.floor(arr / arr.sum() * total_points), 1).astype(np.int64)
    while counts.sum() > total_points:
        counts[int(np.argmax(counts))] -= 1
    counts[int(np.argmax(arr))] += total_points - counts.sum()
    return counts


def sample_link_points(
    rng: np.random.Generator,
    link_meshes: Sequence[tuple[int, str, object]],
    link_part_ids: Sequence[int],
    pc_num_pts: int,
    want_normals: bool = False,
    want_faces: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Sample an area-uniform shuffled cloud `(points (N, 3), part_ids (N,), normals, face_index)`."""
    counts = point_counts_by_area([m.area for _, _, m in link_meshes], pc_num_pts)
    face_offsets = np.cumsum([0] + [len(m.faces) for _, _, m in link_meshes])
    points, part_ids, normals, faces = [], [], [], []
    for offset, count, (link_idx, _, mesh) in zip(
        face_offsets[:-1], counts, link_meshes, strict=True
    ):
        n_pts = int(count)
        face = np.searchsorted(mesh.face_cdf, rng.random(n_pts), side="right")
        face = np.minimum(face, len(mesh.faces) - 1)
        tri = mesh.vertices[mesh.faces[face]]  # (n_pts, 3, 3)
        u = np.sqrt(rng.random((n_pts, 1), dtype=np.float32))
        v = rng.random((n_pts, 1), dtype=np.float32)
        points.append(
            (1.0 - u) * tri[:, 0] + u * (1.0 - v) * tri[:, 1] + u * v * tri[:, 2]
        )
        part_ids.append(np.full(n_pts, link_part_ids[link_idx], dtype=np.int64))
        if want_normals:
            normals.append(mesh.face_normals[face])
        if want_faces:
            faces.append(face + offset)
    order = rng.permutation(pc_num_pts)
    return (
        np.concatenate(points)[order].astype(np.float32),
        np.concatenate(part_ids)[order],
        np.concatenate(normals)[order] if want_normals else None,
        np.concatenate(faces)[order].astype(np.int64) if want_faces else None,
    )


def concat_link_meshes(
    link_meshes: Sequence[tuple[int, str, object]],
) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate link meshes into `(vertices (V, 3) float32, faces (F, 3) int64)`."""
    vertices, faces, offset = [], [], 0
    for _, _, mesh in link_meshes:
        vertices.append(mesh.vertices)
        faces.append(mesh.faces.astype(np.int64) + offset)
        offset += len(mesh.vertices)
    return np.concatenate(vertices), np.concatenate(faces)


def sample_articulation_triplet(
    rng: np.random.Generator,
    part_ids: np.ndarray,
    n_anchors: int,
    n_negatives: int,
    uid: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `(anchor (A,), positive (A, 1), negative (A, K))` int32 point indices."""
    flat = np.argsort(part_ids, kind="stable")
    parts, starts, counts = np.unique(
        part_ids[flat], return_index=True, return_counts=True
    )
    valid = np.flatnonzero(counts >= 2)
    if parts.size < 2 or valid.size == 0:
        raise ValueError(f"uid={uid}: fewer than two non-empty parts")

    a_rank = valid[rng.integers(0, valid.size, size=n_anchors)]
    a_start, a_count = starts[a_rank], counts[a_rank]
    a_off = rng.integers(0, a_count)
    anchor_idx = flat[a_start + a_off]

    pos_off = rng.integers(
        0, (a_count - 1)[:, None], size=(n_anchors, 1), dtype=np.int32
    )
    pos_off += pos_off >= a_off[:, None]
    pos_idx = flat[a_start[:, None] + pos_off]

    n_rank = rng.integers(
        0, parts.size - 1, size=(n_anchors, n_negatives), dtype=np.int32
    )
    n_rank += n_rank >= a_rank[:, None]
    neg_idx = flat[starts[n_rank] + rng.integers(0, counts[n_rank])]
    # Ship int32 indices to halve DataLoader/H2D bandwidth; cast to long on device.
    return tuple(
        torch.from_numpy(np.ascontiguousarray(arr, dtype=np.int32))
        for arr in (anchor_idx, pos_idx, neg_idx)
    )
