"""Forward kinematics of a `PrecomputedAsset` at a joint state theta, and the per-link screws in the normalized
frame. Shape letters: L links (all_link_names order)."""

import numpy as np

from src.joints import JOINT_PRISMATIC, JOINT_REVOLUTE
from src.screw import rodrigues


def axis_angle(axis, angle):
    """(4, 4) float64 rotation by `angle` about the unit (3,) `axis`: the rotated basis vectors are its columns."""
    t = np.eye(4)
    t[:3, :3] = rodrigues(np.eye(3), axis, angle).T
    return t


def link_transforms(asset, theta):
    """(L, 4, 4) float64 link -> root-frame transforms at theta (L,); identity on unreachable links."""
    types = asset.joint_types
    world = np.tile(np.eye(4), (asset.n_links, 1, 1))
    for i in asset.topo_order:
        p = asset.parent_idx[i]
        if p < 0:
            continue
        if types[i] in ("revolute", "continuous"):
            motion = axis_angle(asset.joint_axis[i], theta[i])
        elif types[i] == "prismatic":
            motion = np.eye(4)
            motion[:3, 3] = asset.joint_axis[i] * theta[i]
        else:
            motion = np.eye(4)
        world[i] = world[p] @ asset.joint_origin[i] @ motion
    return world


def link_kinematics(asset, world, theta, center, scale):
    """Per-link screws and joint data in the normalized frame x' = (x - center) * scale.

    Returns twists (L, 6) float32 as (omega | v) reduced at the origin, theta_min / theta_max / theta /
    joint_scale (L, 1) float32, joint_class (L,) int64; zero (joint_scale 1) on fixed and root links.
    Link i is moved by the joint of its part-owning link; joint_scale is the flow divisor s_k: pi on a
    hinge, world units per normalized unit on a slide.
    """
    owner = np.asarray(asset.meta["metadata"]["link_part_ids"], dtype=np.int64)  # (L,)
    parent = asset.parent_idx[owner]  # (L,)
    moved = parent >= 0
    joint_frame = world[np.maximum(parent, 0)] @ asset.joint_origin[owner]  # (L, 4, 4)
    axis_w = np.einsum("lij,lj->li", joint_frame[:, :3, :3], asset.joint_axis[owner])
    axis_w /= np.maximum(np.linalg.norm(axis_w, axis=1, keepdims=True), 1e-12)
    jclass = np.where(moved, asset.joint_class[owner], 0)
    revolute, prismatic = jclass == JOINT_REVOLUTE, jclass == JOINT_PRISMATIC

    joint_point = (joint_frame[:, :3, 3] - center) * scale  # (L, 3)
    omega = np.where(revolute[:, None], axis_w, 0.0)
    v = np.where(
        revolute[:, None],
        -np.cross(axis_w, joint_point),
        np.where(prismatic[:, None], axis_w * scale, 0.0),
    )
    joint_scale = np.where(revolute, np.pi, np.where(prismatic, 1.0 / scale, 1.0))
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    return (
        f32(np.concatenate([omega, v], axis=1)),
        f32(np.where(moved[:, None], asset.theta_min[owner], 0.0)),
        f32(np.where(moved[:, None], asset.theta_max[owner], 0.0)),
        f32(np.where(moved, theta[owner], 0.0))[:, None],
        f32(joint_scale)[:, None],
        jclass.astype(np.int64),
    )
