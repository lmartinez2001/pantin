"""Per-part joint readout from clustered twists: type, axis line, world-frame limit configurations.

Joint codes: JOINT_FIXED 0, JOINT_PRISMATIC 1, JOINT_REVOLUTE 2. Screws are
origin-reduced ``[omega | v]`` in the normalized object frame. Labels are
compact ``0..P-1`` unless a function says otherwise.
"""

import numpy as np

from src.joints import (
    ANGULAR_RATIO,
    FIXED_STRENGTH_FLOOR,
    JOINT_FIXED,
    JOINT_PRISMATIC,
    JOINT_REVOLUTE,
)
from src.screw import fit_screw, point_reductions, rotate_about_line


def snap_axis_directions(axis_dir, types, snap_deg=0.0):
    """Snap movable parts' axes (P, 3) to the nearest world axis when within snap_deg; sign-preserving."""
    out = np.asarray(axis_dir, dtype=np.float64).copy()
    cos_thresh = np.cos(np.radians(snap_deg))
    for part in range(out.shape[0]):
        if types[part] == JOINT_FIXED:
            continue
        d = out[part]
        norm = float(np.linalg.norm(d))
        if norm < 1e-9:
            continue
        d = d / norm
        best = int(np.argmax(np.abs(d)))
        if abs(d[best]) >= cos_thresh:
            snapped = np.zeros(3)
            snapped[best] = np.sign(d[best]) or 1.0
            out[part] = snapped
    return out


def _fit_part_screws(points, omega_pts, moment_pts, labels, n_parts, min_points):
    """Exact-LS constant screw and centroid per part -> (screws (P, 6), centroids (P, 3)); zero under min_points."""
    screws = np.zeros((n_parts, 6), dtype=np.float64)
    centroids = np.zeros((n_parts, 3), dtype=np.float64)
    for part in range(n_parts):
        mask = labels == part
        if not mask.any():
            continue
        centroids[part] = points[mask].mean(axis=0)
        if mask.sum() >= min_points:
            screws[part] = fit_screw(points[mask], omega_pts[mask], moment_pts[mask])
    return screws, centroids


def _vote_axis_point(part_points, part_omega, part_moment, min_points):
    """Median of the per-point votes q_i = x_i + omega_i x m_i / ||omega_i||^2 (each point's own axis projection).

    Points with ||omega_i|| below half the part median are junk-twist outliers
    and do not vote, unless that leaves fewer than min_points voters.
    """
    omega_norm_sq = np.einsum("ij,ij->i", part_omega, part_omega)
    voters = omega_norm_sq >= (0.5 * np.median(np.sqrt(omega_norm_sq))) ** 2
    if voters.sum() < min(min_points, len(part_points)):
        voters = np.ones(len(part_points), dtype=bool)
    votes = part_points[voters] + np.cross(
        part_omega[voters], part_moment[voters]
    ) / np.maximum(omega_norm_sq[voters, None], 1e-12)
    return np.median(votes, axis=0)


def predict_part_joints(
    points, twists, labels, n_parts=None, min_points=10, static_part=None
):
    """Joint type and axis per clustered part, from the per-point twist field.

    points (N, 3); twists (N, 6) origin-reduced; labels (N,) int,
    compact 0..P-1. Returns dict: ``screws`` (P, 6), ``centroids`` (P, 3),
    ``types`` (P,) int8, ``axis_dir`` (P, 3) unit, ``axis_point`` (P, 3);
    zeros when fixed. Revolute direction from the LS fit, position from the
    moment vote; prismatic direction ``v`` through the centroid. No limits.
    ``static_part``: the label of the one fixed part; every other part then moves, however weak its twist (an
    articulated object is one static body and K - 1 moving parts), instead of the relative-strength floor.
    """
    points = np.asarray(points, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if n_parts is None:
        n_parts = int(labels.max()) + 1
    omega_pts, moment_pts = point_reductions(np.asarray(twists), points)
    screws, centroids = _fit_part_screws(
        points, omega_pts, moment_pts, labels, n_parts, min_points
    )
    if static_part is None:
        types = classify_part_joint_types(screws, centroids)
    else:
        types = classify_part_joint_types(screws, centroids, fixed_fraction=0.0)
        types[static_part] = JOINT_FIXED

    axis_dir = np.zeros((n_parts, 3), dtype=np.float64)
    axis_point = np.zeros((n_parts, 3), dtype=np.float64)
    for part in range(n_parts):
        omega, v = screws[part, :3], screws[part, 3:]
        if types[part] == JOINT_REVOLUTE:
            axis_dir[part] = omega / max(float(np.linalg.norm(omega)), 1e-12)
            mask = labels == part
            axis_point[part] = _vote_axis_point(
                points[mask], omega_pts[mask], moment_pts[mask], min_points
            )
        elif types[part] == JOINT_PRISMATIC:
            axis_dir[part] = v / max(float(np.linalg.norm(v)), 1e-12)
            axis_point[part] = centroids[part]

    return {
        "screws": screws,
        "centroids": centroids,
        "types": types,
        "axis_dir": axis_dir,
        "axis_point": axis_point,
        "strength": screw_strength(screws, centroids),
    }


def readout_part_joints(
    points,
    twists,
    labels,
    n_parts=None,
    *,
    normals=None,
    one_static: bool = True,
    static_part_id=None,
    axis_snap: float = 55.0,
    mount_normal: bool = True,
    hinge_select: bool = False,
):
    """Canonical per-part joint readout: screw fitting plus static-body, axis-snap, and mount-normal rules."""
    if static_part_id is None and one_static:
        from src.inference.clustering.refine import static_part

        static_part_id = static_part(labels, twists)
    joints = predict_part_joints(
        points, twists, labels, n_parts=n_parts, static_part=static_part_id
    )
    if axis_snap > 0:
        joints["axis_dir"] = snap_axis_directions(
            joints["axis_dir"], joints["types"], axis_snap
        )
    if mount_normal and normals is not None:
        weak = np.flatnonzero(
            (joints["types"] != JOINT_FIXED)
            & (joints["strength"] < FIXED_STRENGTH_FLOOR)
        )
        joints["axis_dir"] = mount_axes(
            points, normals, labels, joints["axis_dir"], weak
        )
    if hinge_select:
        joints["axis_dir"], joints["axis_point"] = select_revolute_hypotheses(
            points, labels, joints["types"], joints["axis_dir"], joints["axis_point"]
        )
    return joints


def screw_strength(part_twists, part_centroids):
    """(P,) each part's screw norm (angular, moment at its centroid) relative to the strongest part: the quantity
    `classify_part_joint_types` compares with its fixed floor."""
    part_twists = np.asarray(part_twists, dtype=np.float64)
    angular = part_twists[:, :3]
    moment_c = part_twists[:, 3:] + np.cross(
        angular, np.asarray(part_centroids, dtype=np.float64)
    )
    total = np.hypot(
        np.linalg.norm(angular, axis=-1), np.linalg.norm(moment_c, axis=-1)
    )
    return total / max(float(total.max(initial=0.0)), 1e-12)


def mount_axes(points, normals, labels, axis_dir, parts, radius=0.06, min_points=10):
    """Axes (P, 3) with those of `parts` replaced by the world axis the surface around the part faces: the
    largest mean |normal| component of the other parts' points within `radius` of the part (its own points when
    fewer than `min_points` are near). For a part the twist field does not see (a knob, a button, a drawer front):
    it moves along, or turns about, the normal of the surface it is mounted on."""
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    out = np.asarray(axis_dir, dtype=np.float64).copy()
    for part in parts:  # a few parts per object, each its own neighbourhood query
        mine = np.flatnonzero(labels == part)
        other = np.flatnonzero(labels != part)
        near = np.zeros(0, dtype=np.int64)
        if mine.size and other.size:
            query = points[mine[:: max(1, mine.size // 200)]]  # (<= 200, 3)
            hits = cKDTree(points[other]).query_ball_point(query, radius)
            near = np.unique(np.concatenate(hits).astype(np.int64))
        around = normals[other[near]] if near.size >= min_points else normals[mine]
        out[part] = np.eye(3)[np.abs(around).mean(axis=0).argmax()]
    return out


def select_revolute_hypotheses(
    points,
    labels,
    types,
    axis_dir,
    axis_point,
    probe_deg=40.0,
    contact_tau=0.03,
    max_part_points=4000,
    max_static_points=20000,
):
    """Pick each revolute part's hinge line and motion sense by penetration.

    Candidates are the voted line plus, for a near-axis-aligned direction, the
    part-bbox edges parallel to the axis and the center line, each in both
    senses. Each is scored by the fraction of points that land within
    ``contact_tau`` of the static body after a ``probe_deg`` swing; ties within
    0.02 break toward the voted line, then the smaller offset from it. Parts
    under 20 points, or covering the whole cloud, are left alone.
    Returns (axis_dir, axis_point) (P, 3) copies, the sense folded into the sign.
    """
    from scipy.spatial import cKDTree

    points = np.asarray(points, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    dirs = np.asarray(axis_dir, dtype=np.float64).copy()
    pts_out = np.asarray(axis_point, dtype=np.float64).copy()
    probe = np.radians(probe_deg)
    rng = np.random.default_rng(0)

    for part in range(dirs.shape[0]):
        if types[part] != JOINT_REVOLUTE:
            continue
        mask = labels == part
        n_part = int(mask.sum())
        if n_part < 20 or n_part == len(points):
            continue
        part_pts = points[mask]
        static_pts = points[~mask]
        if len(part_pts) > max_part_points:
            part_pts = part_pts[
                rng.choice(len(part_pts), max_part_points, replace=False)
            ]
        if len(static_pts) > max_static_points:
            static_pts = static_pts[
                rng.choice(len(static_pts), max_static_points, replace=False)
            ]
        tree = cKDTree(static_pts)

        d = dirs[part]
        norm = float(np.linalg.norm(d))
        if norm < 1e-9:
            continue
        d = d / norm
        vote = pts_out[part]

        cands = [vote]
        ax = int(np.argmax(np.abs(d)))
        if abs(d[ax]) >= 0.95:
            lo, hi = part_pts.min(axis=0), part_pts.max(axis=0)
            o = [i for i in range(3) if i != ax]
            for u in (lo[o[0]], hi[o[0]]):
                for v in (lo[o[1]], hi[o[1]]):
                    q = vote.copy()
                    q[o[0]], q[o[1]] = u, v
                    cands.append(q)
            q = vote.copy()
            q[o[0]] = 0.5 * (lo[o[0]] + hi[o[0]])
            q[o[1]] = 0.5 * (lo[o[1]] + hi[o[1]])
            cands.append(q)

        hyps = []
        for ci, anchor in enumerate(cands):
            for sign in (1.0, -1.0):
                moved = rotate_about_line(part_pts, anchor, d, sign * probe)
                dist, _ = tree.query(moved, k=1, workers=-1)
                pen = float((dist < contact_tau).mean())
                offset = float(np.linalg.norm(np.cross(anchor - vote, d)))
                hyps.append((pen, 0 if ci == 0 else 1, offset, anchor, sign))
        best_pen = min(h[0] for h in hyps)
        pen, _, _, anchor, sign = min(
            (h for h in hyps if h[0] <= best_pen + 0.02),
            key=lambda h: (h[1], h[2]),
        )
        pts_out[part] = anchor
        if sign < 0:
            dirs[part] = -dirs[part]
    return dirs, pts_out


def classify_part_joint_types(
    part_twists,
    part_centroids,
    angular_ratio=ANGULAR_RATIO,
    fixed_fraction=FIXED_STRENGTH_FLOOR,
):
    """Type each part fixed / prismatic / revolute from its screw (P, 6) and centroid (P, 3) -> (P,) int8.

    Scale-free: REVOLUTE iff ``||omega|| > angular_ratio * ||m(x_c)||`` with
    ``m(x_c) = v + omega x x_c`` the moment at the part's own centroid; FIXED
    when the total norm is below ``fixed_fraction`` of the strongest part's.
    """
    part_twists = np.asarray(part_twists, dtype=np.float64)
    centroids = np.asarray(part_centroids, dtype=np.float64)
    angular = part_twists[:, :3]
    moment_c = part_twists[:, 3:] + np.cross(angular, centroids)
    angular_norm = np.linalg.norm(angular, axis=-1)
    moment_norm = np.linalg.norm(moment_c, axis=-1)
    total = np.hypot(angular_norm, moment_norm)
    floor = max(fixed_fraction * float(total.max(initial=0.0)), 1e-6)
    types = np.where(
        angular_norm > angular_ratio * moment_norm, JOINT_REVOLUTE, JOINT_PRISMATIC
    )
    types = np.where(total <= floor, JOINT_FIXED, types)
    return types.astype(np.int8)


def decode_world_boundaries(
    points,
    labels,
    part_ids,
    part_twists,
    joint_types,
    axis_dir,
    axis_point,
    theta_lower,
    theta_upper,
    norm_center,
    norm_scale,
    root_part_id=None,
):
    """Decode per-part joint limits into world-frame limiting configurations.

    points (N, 3) normalized, ``x_norm = norm_scale * (x_world - norm_center)``;
    labels (N,); part_ids (J,); the joint of each part from predict_part_joints
    (the benchmark's readout): joint_types (J,), axis_dir (J, 3) unit, axis_point
    (J, 3) normalized; part_twists (J, 6) the origin-reduced mean twists the
    bounds search moved along, theta_lower / theta_upper (J,) its roots, nan =
    unknown. FIXED parts and the root stay at rest; a prismatic part translates
    by ``theta * (v . axis_dir)`` along axis_dir, a revolute one rotates by
    ``theta * (omega . axis_dir)`` about its axis line. Each part applies its own
    joint only. Returns dict of float32 arrays: ``joint_type``
    (J,) int8, ``joint_axis_world`` / ``joint_origin_world`` (J, 3),
    ``pc_world`` and ``point_boundary_{lower,upper}_world`` (N, 3),
    ``part_centroids_world[_lower|_upper]`` and
    ``translation_{lower,upper}_world`` (J, 3); nan where undefined.
    """
    points = np.asarray(points, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    part_ids = np.asarray(part_ids, dtype=np.int64)
    part_twists = np.asarray(part_twists, dtype=np.float64)
    axis_dir = np.asarray(axis_dir, dtype=np.float64)
    axis_point = np.asarray(axis_point, dtype=np.float64)
    theta_lower = np.asarray(theta_lower, dtype=np.float64)
    theta_upper = np.asarray(theta_upper, dtype=np.float64)
    norm_center = np.asarray(norm_center, dtype=np.float64).reshape(3)
    norm_scale = float(np.asarray(norm_scale).reshape(()))

    points_world = points / norm_scale + norm_center
    points_lower = np.full_like(points_world, np.nan)
    points_upper = np.full_like(points_world, np.nan)
    centroids_world = np.full((len(part_ids), 3), np.nan, dtype=np.float64)
    centroids_lower = np.full_like(centroids_world, np.nan)
    centroids_upper = np.full_like(centroids_world, np.nan)
    axes_world = np.full_like(centroids_world, np.nan)
    origins_world = np.full_like(centroids_world, np.nan)
    translations_lower = np.full_like(centroids_world, np.nan)
    translations_upper = np.full_like(centroids_world, np.nan)
    part_types = np.asarray(joint_types)
    joint_types = np.full(len(part_ids), JOINT_PRISMATIC, dtype=np.int8)

    for idx, (part_id, twist) in enumerate(zip(part_ids, part_twists)):
        mask = labels == part_id
        if not np.any(mask):
            continue

        part_points = points_world[mask]
        centroid = part_points.mean(axis=0)
        centroids_world[idx] = centroid

        is_root = root_part_id is not None and int(part_id) == int(root_part_id)
        if is_root or part_types[idx] == JOINT_FIXED:
            joint_types[idx] = JOINT_FIXED
            origins_world[idx] = centroid
            points_lower[mask] = part_points
            points_upper[mask] = part_points
            centroids_lower[idx] = centroid
            centroids_upper[idx] = centroid
            translations_lower[idx] = 0.0
            translations_upper[idx] = 0.0
            continue

        direction = axis_dir[idx]
        if part_types[idx] == JOINT_PRISMATIC:
            joint_types[idx] = JOINT_PRISMATIC
            # the twist's speed along the readout's axis, in world units per unit theta
            linear_world = float(twist[3:] @ direction) * direction / norm_scale
            axes_world[idx] = direction
            origins_world[idx] = centroid

            for theta, output_points, output_centroids, output_translations in (
                (theta_lower[idx], points_lower, centroids_lower, translations_lower),
                (theta_upper[idx], points_upper, centroids_upper, translations_upper),
            ):
                if np.isfinite(theta):
                    translation = theta * linear_world
                    output_points[mask] = part_points + translation
                    output_centroids[idx] = centroid + translation
                    output_translations[idx] = translation
            continue

        joint_types[idx] = JOINT_REVOLUTE
        rate = float(
            twist[:3] @ direction
        )  # radians per unit theta about the readout's axis
        axis = direction
        axis_origin_world = axis_point[idx] / norm_scale + norm_center
        axes_world[idx] = axis
        origins_world[idx] = axis_origin_world

        for theta, output_points, output_centroids in (
            (theta_lower[idx], points_lower, centroids_lower),
            (theta_upper[idx], points_upper, centroids_upper),
        ):
            if np.isfinite(theta):
                angle = theta * rate
                output_points[mask] = rotate_about_line(part_points, axis_origin_world, axis, angle)  # fmt: skip
                output_centroids[idx] = rotate_about_line(centroid[None], axis_origin_world, axis, angle)[0]  # fmt: skip

    return {
        "joint_type": joint_types,
        "joint_axis_world": axes_world.astype(np.float32),
        "joint_origin_world": origins_world.astype(np.float32),
        "pc_world": points_world.astype(np.float32),
        "point_boundary_lower_world": points_lower.astype(np.float32),
        "point_boundary_upper_world": points_upper.astype(np.float32),
        "part_centroids_world": centroids_world.astype(np.float32),
        "part_centroids_world_lower": centroids_lower.astype(np.float32),
        "part_centroids_world_upper": centroids_upper.astype(np.float32),
        "translation_lower_world": translations_lower.astype(np.float32),
        "translation_upper_world": translations_upper.astype(np.float32),
    }
