"""Particulate's Table 3 articulated gIoU, computed by THEIR code (thirdp/particulate evaluation_utils), and the
axis error of their reruns, on one object.

Table 3's `fully_per_part_articulated_avg_giou`: parts matched once at rest (Hungarian on centroids), each part's
REST axis-aligned box moved rigidly by its joint to the upper end (articulation state 1: the move is the range
width, here [0, extent]), gIoU of the two moved boxes by point sampling, unmatched parts -1, the two directions
averaged. Their backward pass moves the pred box by the GT transform and the GT box by the pred one; kept as is.
The hierarchy is a star under a virtual root: every part moves by its own joint only, as our GT motion does.

AE: the undirected angle between the matched axes (same rest matching), over pairs where both the true and the
predicted joint move, whatever their types.
"""

import os
import sys
import types
from functools import lru_cache

import numpy as np

from src.eval.partseg_metrics import PARTICULATE_SCALE
from src.joints import JOINT_FIXED, JOINT_PRISMATIC, JOINT_REVOLUTE

_ROOT = os.environ.get(
    "PARTICULATE_DIR",
    os.path.join(os.path.dirname(__file__), "..", "..", "thirdp", "particulate"),
)


def particulate_available() -> bool:
    """Return True if the optional `thirdp/particulate` submodule (or `PARTICULATE_DIR`) is present."""
    root = os.path.abspath(os.environ.get("PARTICULATE_DIR", _ROOT))
    return os.path.isdir(os.path.join(root, "particulate"))


def _symmetric_chamfer(a, b):
    """Symmetric Chamfer distance (mean squared NN both ways) without pytorch3d/CUDA."""
    from scipy.spatial import cKDTree

    if len(a) == 0 or len(b) == 0:
        return float("inf")
    return float(
        (cKDTree(b).query(a)[0] ** 2).mean() + (cKDTree(a).query(b)[0] ** 2).mean()
    )


@lru_cache(maxsize=1)
def _particulate_api():
    """Lazily import Particulate's evaluation utilities (optional third-party submodule)."""
    root = os.path.abspath(_ROOT)
    if not os.path.isdir(os.path.join(root, "particulate")):
        raise ImportError(
            f"Particulate submodule not found at {root}. "
            "Initialize submodules (`git submodule update --init`) or set PARTICULATE_DIR."
        )
    if "pytorch3d.loss" not in sys.modules:
        stub = types.ModuleType("pytorch3d.loss")
        stub.chamfer_distance = None
        sys.modules.setdefault("pytorch3d", types.ModuleType("pytorch3d"))
        sys.modules["pytorch3d.loss"] = stub
    sys.path.insert(0, root)
    try:
        from particulate import articulation_utils, evaluation_utils
    finally:
        if sys.path and sys.path[0] == root:
            sys.path.pop(0)
    evaluation_utils.symmetric_chamfer_distance = _symmetric_chamfer
    return articulation_utils, evaluation_utils


def _particulate_joints(types_, axis_dir, axis_point, extents):
    """Build Particulate's joint arrays for `P` parts plus a virtual root at index `P`."""
    art_utils, _ = _particulate_api()
    n = len(types_)
    t = np.append(np.asarray(types_), 0)  # (P+1,)
    d = np.zeros((n + 1, 3))
    d[:n] = axis_dir
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    q = np.zeros((n + 1, 3))
    q[:n] = axis_point
    rng = np.zeros((n + 1, 2))
    rng[:n, 1] = extents
    is_rev, is_pri = t == JOINT_REVOLUTE, t == JOINT_PRISMATIC
    plucker = art_utils.axis_point_to_plucker(d, q)  # (P+1, 6)
    hierarchy = [(n, k) for k in range(n)]
    return (
        hierarchy,
        is_rev,
        is_pri,
        plucker,
        rng * is_rev[:, None],
        d,
        rng * is_pri[:, None],
    )


def _transforms(ids, boxes, joints):
    """Compute per-part rigid transforms at articulation state 1."""
    art_utils, _ = _particulate_api()
    hierarchy, is_rev, is_pri, plucker, rev_rng, pri_axis, pri_rng = joints
    return art_utils.articulate_bbox(
        boxes.reshape(-1, 3),
        np.repeat(ids, 8)[:, None],
        hierarchy,
        is_rev,
        is_pri,
        plucker,
        rev_rng,
        pri_axis,
        pri_rng,
        1.0,
    )


def table3_scores(points, pred, pred_joints, pred_ext, gt, gt_joints, gt_ext, seed=0):
    """Compute Particulate Table-3 articulated gIoU and per-joint axis errors (`ae_t3`)."""
    _, eval_utils = _particulate_api()
    np.random.seed(seed)
    m_pg = eval_utils.hungarian_matching_cdist(points, pred, points, gt)
    m_gp = eval_utils.hungarian_matching_cdist(points, gt, points, pred)
    up, ug = np.unique(pred), np.unique(gt)
    box_p = np.array([eval_utils.pcd_to_aabb(points[pred == i]) for i in up])
    box_g = np.array([eval_utils.pcd_to_aabb(points[gt == i]) for i in ug])
    tp = _transforms(up, box_p, _particulate_joints(*pred_joints, pred_ext))
    tg = _transforms(ug, box_g, _particulate_joints(*gt_joints, gt_ext))
    fwd = [
        eval_utils.sampling_giou(
            box_p[i], box_g[int(m_pg[i, 0])], tp[i], tg[int(m_pg[i, 0])]
        )[0]
        if m_pg[i, 0] >= 0
        else -1.0
        for i in range(len(up))
    ]
    bwd = [
        eval_utils.sampling_giou(
            box_p[int(m_gp[j, 0])], box_g[j], tg[j], tp[int(m_gp[j, 0])]
        )[0]
        if m_gp[j, 0] >= 0
        else -1.0
        for j in range(len(ug))
    ]
    ae = []
    for i in range(len(up)):
        j = int(m_pg[i, 0])
        if j < 0 or pred_joints[0][i] == 0 or gt_joints[0][j] == 0:
            continue
        a, b = np.asarray(pred_joints[1][i], float), np.asarray(gt_joints[1][j], float)
        c = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
        ae.append(round(float(np.degrees(np.arccos(min(c, 1.0)))), 3))
    return {"giou_t3": float((np.mean(fwd) + np.mean(bwd)) / 2), "ae_t3": ae}


def _line_distance(d1, q1, d2, q2):
    """Distance between lines `(d1, q1)` and `(d2, q2)`, each `(3,)` direction and point."""
    n = np.cross(d1, d2)
    if np.linalg.norm(n) < 1e-9 * np.linalg.norm(d1) * np.linalg.norm(d2):
        return float(np.linalg.norm(np.cross(q2 - q1, d1)) / np.linalg.norm(d1))
    return float(abs((q2 - q1) @ n) / np.linalg.norm(n))


def particulate_scores(points, pred, pred_joints, pred_ext, gt, gt_joints, gt_ext):
    """Evaluate Particulate Table 2/3 metrics and hinge line errors (`le_t3`) in Particulate's frame."""
    _, eval_utils = _particulate_api()
    s = PARTICULATE_SCALE
    types_p, dir_p, point_p = pred_joints
    types_g, dir_g, point_g = gt_joints

    def scale_ext(t, e):
        return np.where(np.asarray(t) == JOINT_PRISMATIC, np.asarray(e) * s, e)

    jp = _particulate_joints(
        types_p, dir_p, np.asarray(point_p) * s, scale_ext(types_p, pred_ext)
    )
    jg = _particulate_joints(
        types_g, dir_g, np.asarray(point_g) * s, scale_ext(types_g, gt_ext)
    )
    x = np.asarray(points, np.float64) * s
    np.random.seed(0)
    r = eval_utils.evaluate_articulate_result(
        x,
        x,
        pred,
        gt,
        jp[0],
        jg[0],
        jp[1],
        jg[1],
        jp[2],
        jg[2],
        jp[3],
        jg[3],
        jp[4],
        jg[4],
        jp[5],
        jg[5],
        jp[6],
        jg[6],
        num_articulation_states=2,
    )
    m_pg = eval_utils.hungarian_matching_cdist(x, pred, x, gt)
    _, per_part, _, _ = eval_utils.compute_per_part_giou(x, x, pred, gt, m_pg)
    valid = sum(v >= 0 for v in per_part.values())
    le = []
    for i in range(len(np.unique(pred))):
        j = int(m_pg[i, 0])
        if j >= 0 and types_p[i] == JOINT_REVOLUTE and types_g[j] == JOINT_REVOLUTE:
            le.append(
                round(
                    _line_distance(
                        np.asarray(dir_p[i], float),
                        np.asarray(point_p[i], float) * s,
                        np.asarray(dir_g[j], float),
                        np.asarray(point_g[j], float) * s,
                    ),
                    5,
                )
            )
    return {
        "pt2_miou": r["rest_per_part_avg_mIoU"],
        "pt2_giou": r["rest_per_part_avg_giou"],
        "pt2_pc": r["rest_per_part_avg_chamfer"],
        "pt3_giou": r["fully_per_part_articulated_avg_giou"],
        "pt3_pc": r["fully_per_part_articulated_avg_chamfer"],
        "pt3_oc": r["fully_articulated_overall_chamfer_distances"],
        "pt_prec": valid / len(np.unique(pred)),
        "pt_rec": valid / len(np.unique(gt)),
        "le_t3": le,
    }


def motionanymesh_scores(pred, pred_joints, gt, gt_joints):
    """MotionAnymesh's five metrics (Xu et al. 2026, arXiv 2603.12936) on one object, keys `ma_*`. Parts matched by
    Hungarian on point IoU (base included); over the GT movable parts: mIoU (unmatched 0), type error (unmatched or
    another type, fixed included), axis angle in [0, pi] radians (signed, their definition) and folded in [0, pi/2]
    where the match moves, hinge line distance in Particulate's frame where both are revolute. Count: the number of
    predicted movable joints equals the GT one. pred (N,) 0..P-1, gt (N,) 0..G-1, *_joints = (types, dir, point)."""
    from scipy.optimize import linear_sum_assignment

    P, G = int(pred.max()) + 1, int(gt.max()) + 1
    inter = np.bincount(pred * G + gt, minlength=P * G).reshape(P, G)  # (P, G)
    union = np.bincount(pred, minlength=P)[:, None] + np.bincount(gt, minlength=G)[None] - inter  # fmt: skip
    iou = inter / np.maximum(union, 1)  # (P, G)
    r, c = linear_sum_assignment(-iou)
    match = np.full(G, -1)
    match[c] = r  # (G,) GT part -> pred part
    tp, dp, qp = (np.asarray(a, float) for a in pred_joints)  # (P,), (P, 3), (P, 3)
    tg, dg, qg = (np.asarray(a, float) for a in gt_joints)  # (G,), (G, 3), (G, 3)
    mov = np.flatnonzero(tg != JOINT_FIXED)
    row = {"ma_count": float((tp != JOINT_FIXED).sum() == mov.size)}
    if not mov.size:
        return row
    m = match[mov]
    row["ma_miou_mov"] = float(np.where(m >= 0, iou[m, mov], 0.0).mean())
    row["ma_type"] = [int(i < 0 or tp[i] != tg[g]) for g, i in zip(mov, m)]
    s = PARTICULATE_SCALE
    axis, pivot = [], []
    for g, i in zip(mov, m):
        if i < 0 or tp[i] == JOINT_FIXED:
            continue
        c = dp[i] @ dg[g] / (np.linalg.norm(dp[i]) * np.linalg.norm(dg[g]) + 1e-12)
        axis.append(round(float(np.arccos(np.clip(c, -1.0, 1.0))), 5))
        if tp[i] == JOINT_REVOLUTE and tg[g] == JOINT_REVOLUTE:
            pivot.append(round(_line_distance(dp[i], qp[i] * s, dg[g], qg[g] * s), 5))
    row["ma_axis"] = axis
    row["ma_axis_fold"] = [round(min(a, np.pi - a), 5) for a in axis]
    row["ma_pivot"] = pivot
    return row


def gt_joints_from_twists(gt, gt_twists, gt_class, gt_extents):
    """Per compact GT part: (types (G,), axis_dir (G, 3), axis_point (G, 3)), extents (G,) from our GT screws."""
    ids = np.unique(gt)
    first = np.array([np.flatnonzero(gt == i)[0] for i in ids])
    tw = np.asarray(gt_twists, float)[first]  # (G, 6)
    t = np.asarray(gt_class).reshape(-1)[first].astype(int)
    w, v = tw[:, :3], tw[:, 3:]
    nw = (w * w).sum(1, keepdims=True)
    point = np.where(nw > 1e-24, np.cross(w, v) / np.maximum(nw, 1e-24), 0.0)
    d = np.where((t == JOINT_REVOLUTE)[:, None], w, v)
    ext = np.array([gt_extents[int(i)] for i in ids])
    return (t, d, point), ext
