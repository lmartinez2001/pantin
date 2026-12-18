"""Per-GT-movable-part limit records matched by Hungarian assignment on part centroids."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.joints import CONTINUOUS_WIDTH


def gt_part_limits(gt, twists, joint_class, theta, theta_min, theta_max, joint_scale):
    """Extract per-GT-part `(class, axis_dir, lo, hi, continuous)` in flow units from the pose."""
    G = int(gt.max()) + 1
    first = np.array([np.flatnonzero(gt == g)[0] for g in range(G)])
    flat = lambda a: np.asarray(a, np.float64).reshape(-1)[first]  # noqa: E731
    tw = np.asarray(twists, np.float64)[first]  # (G, 6) omega | v
    cls = np.asarray(joint_class).reshape(-1)[first].astype(int)
    d = np.where((cls == 2)[:, None], tw[:, :3], tw[:, 3:])
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    s, th = flat(joint_scale), flat(theta)
    lo, hi = (flat(theta_min) - th) / s, (flat(theta_max) - th) / s
    return cls, d, lo, hi, (hi - lo) > CONTINUOUS_WIDTH


def limit_pairs(
    points, gt, gt_limits, pred, pred_types, pred_dir, pred_lo, pred_hi, pred_found=None
):
    """points (N, 3); gt, pred (N,) compact ids; gt_limits = gt_part_limits(...); pred_* per predicted part (P,).
    One record per true movable part: [class, continuous, pred type (-1 unmatched), cos(pred axis, true axis),
    gt_lo, gt_hi, pred_lo, pred_hi, found_lo, found_hi], the predicted interval along the true axis."""
    cls, d, lo, hi, cont = gt_limits
    G, P = len(cls), int(pred.max()) + 1
    points = np.asarray(points, np.float64)
    cg = np.stack([points[gt == g].mean(0) for g in range(G)])
    cp = np.stack([points[pred == k].mean(0) for k in range(P)])
    r, c = linear_sum_assignment(np.linalg.norm(cp[:, None] - cg[None], axis=-1))
    match = np.full(G, -1)
    match[c] = r
    found = (
        np.ones((P, 2), bool) if pred_found is None else np.asarray(pred_found, bool)
    )
    out = []
    for g in np.flatnonzero(cls > 0):
        k = int(match[g])
        if k < 0:
            out.append([int(cls[g]), bool(cont[g]), -1, 0.0, round(float(lo[g]), 5), round(float(hi[g]), 5), 0.0, 0.0, False, False])  # fmt: skip
            continue
        a = np.asarray(pred_dir[k], np.float64)
        cos = float(a @ d[g] / max(float(np.linalg.norm(a)), 1e-12))
        plo, phi, flo, fhi = (
            float(pred_lo[k]),
            float(pred_hi[k]),
            bool(found[k, 0]),
            bool(found[k, 1]),
        )
        if cos < 0:
            plo, phi, flo, fhi = -phi, -plo, fhi, flo
        out.append([int(cls[g]), bool(cont[g]), int(pred_types[k]), round(cos, 4), round(float(lo[g]), 5), round(float(hi[g]), 5), round(plo, 5), round(phi, 5), flo, fhi])  # fmt: skip
    return out
