"""Move predicted (or GT) parts to a target articulation state.

A part's screw is the origin-reduced ``(omega | v)`` in the normalized object
frame; the motion for joint parameter ``theta`` is ``exp(theta * xi_hat)``.
Revolute: ``omega`` unit axis, ``v = -omega x q`` for ``q`` on it, theta in
radians. Prismatic: ``omega = 0``, ``v`` = axis in normalized units, theta in
world units so the displacement is ``theta * v``. Predicted magnitudes are
never used: extents come from the GT, an oracle assist every number computed
through here must state.
"""

import numpy as np

from src.joints import JOINT_PRISMATIC, JOINT_REVOLUTE
from src.screw import rotate_about_line


def articulate_by_screw(points, screw, theta, joint_type):
    """Apply ``exp(theta * xi_hat)`` to points (M, 3) from a raw screw (6,) -> (M, 3) float64."""
    points = np.asarray(points, dtype=np.float64)
    screw = np.asarray(screw, dtype=np.float64)
    omega, v = screw[:3], screw[3:]
    if joint_type == JOINT_REVOLUTE:
        norm_sq = float(omega @ omega)
        if norm_sq < 1e-24:
            return points.copy()
        anchor = np.cross(omega, v) / norm_sq
        return rotate_about_line(points, anchor, omega, theta)
    if joint_type == JOINT_PRISMATIC:
        return points + float(theta) * v[None, :]
    return points.copy()


def articulate_predicted(points, labels, joints, extents):
    """Move every predicted part to its extent along its predicted axis.

    points (N, 3); labels (N,) compact 0..P-1; joints: ``types`` (P,),
    ``axis_dir`` (P, 3), ``axis_point`` (P, 3); extents (P,) in radians
    (revolute) or normalized length (prismatic). Returns (N, 3) float64.
    """
    points = np.asarray(points, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    out = points.copy()
    types = np.asarray(joints["types"])
    axis_dir = np.asarray(joints["axis_dir"], dtype=np.float64)
    axis_point = np.asarray(joints["axis_point"], dtype=np.float64)

    for part in range(len(types)):
        mask = labels == part
        if not mask.any():
            continue
        theta = float(extents[part])
        if abs(theta) < 1e-12:
            continue
        if types[part] == JOINT_REVOLUTE:
            out[mask] = rotate_about_line(
                points[mask], axis_point[part], axis_dir[part], theta
            )
        elif types[part] == JOINT_PRISMATIC:
            direction = axis_dir[part]
            norm = float(np.linalg.norm(direction))
            if norm > 1e-12:
                out[mask] = points[mask] + theta * (direction / norm)[None, :]
    return out


def gt_part_articulation(points, gt, gt_twists, gt_theta_max, gt_joint_class):
    """Articulate the GT parts to their upper limit.

    points (N, 3); gt (N,) part ids; gt_twists (N, 6); gt_theta_max (N,);
    gt_joint_class (N,), all constant within a part. Returns (points (N, 3)
    float64, {part: extent}, {part: type}) with extents in the units
    :func:`articulate_predicted` expects.
    """
    points = np.asarray(points, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.int64)
    gt_twists = np.asarray(gt_twists, dtype=np.float64)
    gt_theta_max = np.asarray(gt_theta_max, dtype=np.float64).reshape(-1)
    gt_joint_class = np.asarray(gt_joint_class, dtype=np.int64).reshape(-1)

    out = points.copy()
    extents = {}
    types = {}
    for part in np.unique(gt):
        mask = gt == part
        first = int(np.flatnonzero(mask)[0])
        screw = gt_twists[first]
        theta = float(gt_theta_max[first])
        joint_type = int(gt_joint_class[first])
        out[mask] = articulate_by_screw(points[mask], screw, theta, joint_type)
        types[int(part)] = joint_type
        if joint_type == JOINT_REVOLUTE:
            extents[int(part)] = theta
        elif joint_type == JOINT_PRISMATIC:
            extents[int(part)] = theta * float(np.linalg.norm(screw[3:]))
        else:
            extents[int(part)] = 0.0
    return out, extents, types


def dominant_gt(gt_in_part):
    """The GT part id holding the plurality of a predicted part's points, gt_in_part (M,) their GT ids
    (ties: the smaller id)."""
    members, counts = np.unique(gt_in_part, return_counts=True)
    return int(members[int(np.argmax(counts))])


def gt_axes_for_predicted_parts(gt, pred, gt_twists, gt_joint_class, n_parts):
    """Per predicted part, the GT axis line of the GT part it mostly covers (plurality of its points).

    gt, pred (N,); gt_twists (N, 6); gt_joint_class (N,). Returns (axis_dir
    (P, 3) unit, axis_point (P, 3), types (P,) int64); zeros for fixed or
    empty parts.
    """
    gt = np.asarray(gt, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    gt_twists = np.asarray(gt_twists, dtype=np.float64)
    gt_joint_class = np.asarray(gt_joint_class, dtype=np.int64).reshape(-1)

    n_parts = int(n_parts)
    axis_dir = np.zeros((n_parts, 3), dtype=np.float64)
    axis_point = np.zeros((n_parts, 3), dtype=np.float64)
    types = np.zeros(n_parts, dtype=np.int64)
    for part in range(n_parts):
        mask = pred == part
        if not mask.any():
            continue
        dominant = dominant_gt(gt[mask])
        first = int(np.flatnonzero(gt == dominant)[0])
        screw = gt_twists[first]
        joint_type = int(gt_joint_class[first])
        types[part] = joint_type
        omega, v = screw[:3], screw[3:]
        if joint_type == JOINT_REVOLUTE:
            norm_sq = float(omega @ omega)
            if norm_sq < 1e-24:
                continue
            axis_dir[part] = omega / np.sqrt(norm_sq)
            axis_point[part] = np.cross(omega, v) / norm_sq  # q_perp on the line
        elif joint_type == JOINT_PRISMATIC:
            norm = float(np.linalg.norm(v))
            if norm > 1e-12:
                axis_dir[part] = v / norm
    return axis_dir, axis_point, types


def extents_for_predicted_parts(gt, pred, gt_extents, n_parts):
    """Give each predicted part the extent of the GT part it mostly covers -> (P,) float64."""
    gt = np.asarray(gt, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    out = np.zeros(int(n_parts), dtype=np.float64)
    for part in range(int(n_parts)):
        mask = pred == part
        if not mask.any():
            continue
        dominant = dominant_gt(gt[mask])
        out[part] = float(gt_extents[dominant])
    return out


def articulate_with_gt_joints(
    points, gt, pred, gt_twists, gt_theta_max, gt_joint_class
):
    """Move each predicted part by the GT joint of the GT part it mostly covers -> (N, 3) float64.

    A perfect segmentation reproduces the GT cloud exactly, so whatever this
    loses is the labelling.
    """
    points = np.asarray(points, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    gt_twists = np.asarray(gt_twists, dtype=np.float64)
    gt_theta_max = np.asarray(gt_theta_max, dtype=np.float64).reshape(-1)
    gt_joint_class = np.asarray(gt_joint_class, dtype=np.int64).reshape(-1)

    out = points.copy()
    for part in np.unique(pred):
        mask = pred == part
        dominant = dominant_gt(gt[mask])
        first = int(np.flatnonzero(gt == dominant)[0])
        out[mask] = articulate_by_screw(
            points[mask],
            gt_twists[first],
            float(gt_theta_max[first]),
            int(gt_joint_class[first]),
        )
    return out
