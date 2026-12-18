"""Part-segmentation metrics matching Particulate's `evaluation_utils.py`.

Pred and GT parts are matched one-to-one by Hungarian assignment on centroid
distance; each unmatched part on either side is charged a penalty (gIoU -1,
mIoU 0, PC half the bbox diagonal). All box scores are axis-aligned. PC is the
sum of the two directed means of SQUARED NN distances, which is what
pytorch3d's symmetric `chamfer_distance` returns and hence what Particulate's
`symmetric_chamfer_distance` averages.

`particulate=True` scores in THEIR frame so every column is comparable to
their tables: coordinates scaled by 1/1.8 (their clouds span [-0.5, 0.5],
ours 2 * normalize_padding = 1.8; the box ratios gIoU / mIoU are scale-free,
PC and line distances are not) and the unmatched-part PC penalty is sqrt(3),
their unit-box diagonal, instead of half the union bbox diagonal.
"""

import numpy as np

from src.joints import JOINT_PRISMATIC, JOINT_REVOLUTE, NORMALIZE_PADDING

GIOU_PENALTY = -1.0
MIOU_PENALTY = 0.0
PARTICULATE_SCALE = 1.0 / (2.0 * NORMALIZE_PADDING)
PARTICULATE_PC_PENALTY = float(np.sqrt(3.0))


def aabb(points):
    """(lo, hi) corners, each (3,), of the axis-aligned box of points (N, 3)."""
    return points.min(axis=0), points.max(axis=0)


def _volume(lo, hi):
    return float(np.prod(np.maximum(hi - lo, 0.0)))


def box_iou_giou(points_a, points_b):
    """(IoU, gIoU) of the axis-aligned boxes of points_a (Na, 3), points_b (Nb, 3)."""
    lo_a, hi_a = aabb(points_a)
    lo_b, hi_b = aabb(points_b)
    inter = _volume(np.maximum(lo_a, lo_b), np.minimum(hi_a, hi_b))
    union = _volume(lo_a, hi_a) + _volume(lo_b, hi_b) - inter
    hull = _volume(np.minimum(lo_a, lo_b), np.maximum(hi_a, hi_b))
    iou = inter / union if union > 0.0 else 0.0
    return iou, (iou - (hull - union) / hull) if hull > 0.0 else iou


def chamfer(points_a, points_b, max_points, rng):
    """Sum of the two directed means of SQUARED NN distances, each side thinned to `max_points`."""
    from scipy.spatial import cKDTree

    def thin(points):
        if points.shape[0] <= max_points:
            return points
        return points[rng.choice(points.shape[0], max_points, replace=False)]

    a, b = thin(points_a), thin(points_b)
    d_ab, _ = cKDTree(b).query(a, k=1)
    d_ba, _ = cKDTree(a).query(b, k=1)
    return float((d_ab**2).mean() + (d_ba**2).mean())


def part_metrics(points, gt, pred, chamfer_points, rng, particulate=False):
    """gIoU / mIoU / PC of pred vs gt labels (N,) on one cloud points (N, 3)."""
    return part_metrics_two_clouds(
        points, pred, points, gt, chamfer_points, rng, particulate=particulate
    )


def part_metrics_two_clouds(
    pred_points, pred, gt_points, gt, chamfer_points, rng, particulate=False
):
    """gIoU / mIoU / PC with pred parts on pred_points (Np, 3) and GT parts on gt_points (Ng, 3).

    Centroid Hungarian matching with penalties; the PC penalty uses the union of
    the two clouds' extents, or Particulate's frame and penalty under
    `particulate` (module docstring). Also returns `n_gt_parts`, `n_pred_parts`,
    `n_matched`.
    """
    from scipy.optimize import linear_sum_assignment

    if particulate:
        pred_points = pred_points * PARTICULATE_SCALE
        gt_points = gt_points * PARTICULATE_SCALE
    gt_masks = [gt == i for i in np.unique(gt)]
    pred_masks = [pred == i for i in np.unique(pred)]
    n_gt, n_pred = len(gt_masks), len(pred_masks)

    pred_cent = np.stack([pred_points[m].mean(axis=0) for m in pred_masks])
    gt_cent = np.stack([gt_points[m].mean(axis=0) for m in gt_masks])
    cost = np.linalg.norm(pred_cent[:, None, :] - gt_cent[None, :, :], axis=-1)
    rows, cols = linear_sum_assignment(cost)

    if particulate:
        pc_penalty = PARTICULATE_PC_PENALTY
    else:
        lo, hi = aabb(np.concatenate([pred_points, gt_points], axis=0))
        pc_penalty = 0.5 * float(np.linalg.norm(hi - lo))

    giou, miou, pcd = [], [], []
    for r, c in zip(rows, cols, strict=True):
        a, b = pred_points[pred_masks[r]], gt_points[gt_masks[c]]
        iou, g = box_iou_giou(a, b)
        miou.append(iou)
        giou.append(g)
        pcd.append(chamfer(a, b, chamfer_points, rng))

    def combine(values, penalty):
        total = float(np.sum(values))
        return 0.5 * (
            (total + (n_pred - len(rows)) * penalty) / n_pred
            + (total + (n_gt - len(rows)) * penalty) / n_gt
        )

    return {
        "giou": combine(giou, GIOU_PENALTY),
        "miou": combine(miou, MIOU_PENALTY),
        "pc": combine(pcd, pc_penalty),
        "n_gt_parts": n_gt,
        "n_pred_parts": n_pred,
        "n_matched": len(rows),
    }


def score_part_joints(
    points,
    gt_part_ids,
    gt_twists,
    gt_joint_class,
    pred_labels,
    pred_joints,
    gt_extents=None,
    particulate=False,
):
    """Joint type and axis vs GT under the same centroid Hungarian matching.

    gt_twists (N, 6) is constant on a part; gt_joint_class in {0 fixed, 1 prismatic,
    2 revolute}. Per matched pair: [gt_type, pred_type, angle_deg, line_dist,
    signed_cos, pred_ext, gt_ext] (-1 undefined, -99 unavailable extent).
    `particulate` reports line_dist in their unit box (x 1/1.8); angles and
    types are frame-free.
    """
    from scipy.optimize import linear_sum_assignment

    gt_ids = np.unique(gt_part_ids)
    gt_centroids = np.stack([points[gt_part_ids == g].mean(axis=0) for g in gt_ids])
    gt_screws, gt_types = [], []
    for g in gt_ids:
        mask = gt_part_ids == g
        gt_screws.append(np.asarray(gt_twists)[mask].mean(axis=0))
        values, counts = np.unique(np.asarray(gt_joint_class)[mask], return_counts=True)
        gt_types.append(int(values[np.argmax(counts)]))
    gt_screws = np.stack(gt_screws)

    pred_ids = np.unique(pred_labels)
    pred_centroids = pred_joints["centroids"][pred_ids]

    cost = np.linalg.norm(
        pred_centroids[:, None, :] - gt_centroids[None, :, :], axis=-1
    )
    rows, cols = linear_sum_assignment(cost)

    confusion = np.zeros((3, 3), dtype=np.int64)
    pairs = []
    for r, c in zip(rows, cols, strict=True):
        pred_part = int(pred_ids[r])
        pred_type = int(pred_joints["types"][pred_part])
        gt_type = gt_types[c]
        confusion[gt_type, pred_type] += 1

        angle_deg, line_dist, signed_cos = -1.0, -1.0, 0.0
        if pred_type == gt_type and gt_type in (JOINT_PRISMATIC, JOINT_REVOLUTE):
            d_pred = pred_joints["axis_dir"][pred_part]
            omega, v = gt_screws[c, :3], gt_screws[c, 3:]
            if gt_type == JOINT_REVOLUTE:
                d_gt = omega / max(float(np.linalg.norm(omega)), 1e-12)
                gt_point = np.cross(omega, v) / max(float(omega @ omega), 1e-12)
                offset = gt_point - pred_joints["axis_point"][pred_part]
                line_dist = float(np.linalg.norm(np.cross(offset, d_pred)))
                if particulate:
                    line_dist *= PARTICULATE_SCALE
            else:
                d_gt = v / max(float(np.linalg.norm(v)), 1e-12)
            # signed_cos < 0 with a small angle is a flipped motion sense.
            signed_cos = float(
                np.clip(
                    d_pred @ d_gt / max(float(np.linalg.norm(d_pred)), 1e-12),
                    -1.0,
                    1.0,
                )
            )
            angle_deg = float(np.degrees(np.arccos(min(abs(signed_cos), 1.0))))
        # Extents in articulate_predicted's units: radians revolute, normalized length prismatic.
        pred_ext, gt_ext = -99.0, -99.0
        if gt_type in (JOINT_PRISMATIC, JOINT_REVOLUTE):
            gt_ext = float(gt_extents[int(gt_ids[c])]) if gt_extents else -99.0
            if pred_joints.get("ranges") is not None:
                pred_ext = float(np.asarray(pred_joints["ranges"])[pred_part, 1])
        pairs.append(
            [
                gt_type,
                pred_type,
                round(angle_deg, 3),
                round(line_dist, 4),
                round(signed_cos, 4),
                round(pred_ext, 4),
                round(gt_ext, 4),
            ]
        )

    movable = [p for p in pairs if p[0] == p[1] and p[0] in (1, 2) and p[2] >= 0]
    flips = sum(1 for p in movable if p[4] < 0)
    return {
        "type_confusion": confusion.tolist(),
        "n_matched": len(pairs),
        "pairs": pairs,
        "n_scored_axes": len(movable),
        "n_sign_flips": flips,
    }
