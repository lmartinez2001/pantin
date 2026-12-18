"""Evaluation protocol, prediction record, and registered per-object metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.eval.datasets import CLOUD_SEED
from src.eval.partseg_metrics import (
    part_metrics,
    part_metrics_two_clouds,
    score_part_joints,
)
from src.inference.bounds import RANGE_STATS, clamp_slide_roots, roots_to_extents
from src.inference.clustering.base import densify_labels
from src.inference.joints import readout_part_joints
from src.joints import (
    CONTINUOUS_WIDTH,
    FIXED_STRENGTH_FLOOR,
    JOINT_FIXED,
    JOINT_REVOLUTE,
)

ART_ORACLES = ("static", "none", "axis", "origin", "all")
ART_RANGES = ("gt", "barrier")
RANGE_SOURCES = ("barrier", "head")
NOISE_NORMAL_MODES = ("pca", "keep")


@dataclass(frozen=True)
class Protocol:
    """Evaluation settings shared across all objects in an evaluation run."""

    k: str = "metadata"  # "metadata" (GT part count) or an integer string
    seed: int = 0
    points: int = 100000  # 0 keeps all points
    chamfer_points: int = 4096
    particulate_frame: bool = False
    articulated: bool = True
    art_oracle: str = "none"
    art_ranges: str = "gt"
    bounds_step: float = 0.02
    bounds_max_steps: int = 100
    axis_snap: float = 55.0
    hinge_select: bool = False
    one_static: bool = True
    mount_normal: bool = True
    weak_still: bool = True
    slide_clamp: bool = True
    range_source: str = "barrier"
    range_stat: str = "mean"
    noise: float = 0.0
    view: int = 0
    n_views: int = 1
    noise_normals: str = "pca"
    normal_k: int = 64

    def __post_init__(self) -> None:
        if self.k != "metadata":
            try:
                k_val = int(self.k)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Protocol.k must be 'metadata' or a positive int, got {self.k!r}"
                ) from exc
            if k_val < 1:
                raise ValueError(f"Protocol.k must be >= 1, got {k_val}")
        if self.art_oracle not in ART_ORACLES:
            raise ValueError(
                f"Protocol.art_oracle={self.art_oracle!r}: expected one of {ART_ORACLES}"
            )
        if self.art_ranges not in ART_RANGES:
            raise ValueError(
                f"Protocol.art_ranges={self.art_ranges!r}: expected one of {ART_RANGES}"
            )
        if self.range_source not in RANGE_SOURCES:
            raise ValueError(
                f"Protocol.range_source={self.range_source!r}: expected one of {RANGE_SOURCES}"
            )
        if self.range_stat not in RANGE_STATS:
            raise ValueError(
                f"Protocol.range_stat={self.range_stat!r}: expected one of {RANGE_STATS}"
            )
        if self.noise_normals not in NOISE_NORMAL_MODES:
            raise ValueError(
                f"Protocol.noise_normals={self.noise_normals!r}: expected one of {NOISE_NORMAL_MODES}"
            )
        if self.bounds_step <= 0 or self.bounds_max_steps < 1:
            raise ValueError(
                f"bounds_step ({self.bounds_step}) must be > 0 and bounds_max_steps ({self.bounds_max_steps}) >= 1"
            )
        if self.noise < 0 or self.view < 0 or self.n_views < 1:
            raise ValueError(
                f"Invalid perturbation parameters: noise={self.noise}, view={self.view}, n_views={self.n_views}"
            )

    def describe(self) -> dict[str, Any]:
        """Serialize protocol fields with human-readable `K` and `extents` annotations."""
        desc = dict(self.__dict__)
        desc["cloud_seed"] = CLOUD_SEED
        desc["K"] = "GT" if self.k == "metadata" else self.k
        desc["extents"] = (
            {"gt": "GT (oracle)", "barrier": "barrier roots"}[self.art_ranges]
            if self.articulated
            else "not scored"
        )
        return desc


@dataclass
class Record:
    """Per-(object, readout stage) prediction payload consumed by metric functions."""

    uid: str
    dataset: str
    index: int
    name: str
    points: np.ndarray  # (N, 3) float32
    gt: np.ndarray  # (N,) int64
    labels: np.ndarray  # (N,) int64
    n_clusters: int
    twists: np.ndarray  # (N, 6)
    gt_twists: np.ndarray  # (N, 6)
    gt_class: np.ndarray  # (N,) int64
    gt_theta_max: np.ndarray  # (N,)
    info: dict[str, Any]
    seconds: float
    encode_s: float
    cache: dict[Any, Any] = field(default_factory=dict)
    roots: tuple[np.ndarray, np.ndarray] | None = None
    gt_theta_min: np.ndarray | None = None
    gt_theta: np.ndarray | None = None
    gt_joint_scale: np.ndarray | None = None
    normals: np.ndarray | None = None


def predicted_joints(
    rec: Record, p: Protocol, dense: np.ndarray, n_parts: int, static: int | None = None
) -> dict[str, np.ndarray]:
    """Run canonical joint readout on `rec` under protocol `p`."""
    return readout_part_joints(
        rec.points,
        rec.twists,
        dense,
        n_parts=n_parts,
        normals=rec.normals,
        one_static=p.one_static,
        static_part_id=static,
        axis_snap=p.axis_snap,
        mount_normal=p.mount_normal,
        hinge_select=p.hinge_select,
    )


def gt_articulation(rec: Record):
    """Return `(gt_articulated_points (N, 3), {gt_part: extent})`, cached per object."""
    if "gt_art" not in rec.cache:
        from src.inference.articulate import gt_part_articulation

        pts, extents, _ = gt_part_articulation(
            rec.points, rec.gt, rec.gt_twists, rec.gt_theta_max, rec.gt_class
        )
        rec.cache["gt_art"] = (pts, extents)
    return rec.cache["gt_art"]


def dense_joints(rec: Record, p: Protocol):
    """Return `(dense_labels, n_parts, joints_dict)` cached per readout stage."""
    key = ("joints", rec.name)
    if key not in rec.cache:
        dense, _ = densify_labels(rec.labels)
        n_parts = int(dense.max()) + 1
        rec.cache[key] = (dense, n_parts, predicted_joints(rec, p, dense, n_parts))
    return rec.cache[key]


def segmentation(rec: Record, p: Protocol) -> dict[str, Any]:
    """Rest-pose part segmentation metrics (gIoU, mIoU, PC) and part counts."""
    rng = np.random.default_rng(p.seed)
    return {
        "gt_k": int(np.unique(rec.gt).size),
        "requested_k": int(rec.n_clusters),
        "recovered_k": int(np.unique(rec.labels).size),
        **part_metrics(
            rec.points, rec.gt, rec.labels, p.chamfer_points, rng, p.particulate_frame
        ),
    }


def joints(rec: Record, p: Protocol) -> dict[str, Any]:
    """Matched per-part joint type confusion, axis angle error, and hinge line distance."""
    dense, _, pred = dense_joints(rec, p)
    extents = gt_articulation(rec)[1] if p.articulated else None
    if p.art_ranges == "barrier" and rec.roots is not None:
        pred = {**pred, "ranges": roots_to_extents(rec.roots[0], pred["types"])}
    return {
        "joints": score_part_joints(
            rec.points,
            rec.gt,
            rec.gt_twists,
            rec.gt_class,
            dense,
            pred,
            gt_extents=extents,
            particulate=p.particulate_frame,
        )
    }


def articulated(rec: Record, p: Protocol) -> dict[str, Any]:
    """Articulated part metrics (gIoU/mIoU/PC, Particulate Table 3, and MotionAnymesh metrics)."""
    if not p.articulated:
        return {}
    from src.eval.table3 import (
        gt_joints_from_twists,
        motionanymesh_scores,
        particulate_available,
        particulate_scores,
        table3_scores,
    )
    from src.inference.articulate import (
        articulate_predicted,
        articulate_with_gt_joints,
        extents_for_predicted_parts,
        gt_axes_for_predicted_parts,
    )

    gt_pts, gt_extents = gt_articulation(rec)
    dense, n_parts, base = dense_joints(rec, p)
    levels = (
        ["static", "none", "axis", "origin"]
        if p.art_oracle == "all"
        else [p.art_oracle]
    )
    gt_axes = None
    if any(lv not in ("none", "static") for lv in levels):
        gt_axes = gt_axes_for_predicted_parts(
            rec.gt, dense, rec.gt_twists, rec.gt_class, n_parts
        )
    row: dict[str, Any] = {}
    barrier = p.art_ranges == "barrier"
    gt_dense, _ = densify_labels(rec.gt)
    gt_t3 = gt_joints_from_twists(rec.gt, rec.gt_twists, rec.gt_class, gt_extents)
    if barrier:
        roots, found = rec.roots
        movable = np.asarray(base["types"]) != JOINT_FIXED
        if movable.any():
            for side_idx, side in enumerate(("lower", "upper")):
                row[f"range_found_{side}"] = float(found[movable, side_idx].mean())

    for lv in levels:
        j = dict(base)
        if lv in ("axis", "origin"):
            o_dir, o_point, o_types = gt_axes
            j["types"], j["axis_dir"] = o_types, o_dir
            point = o_point if lv == "origin" else base["axis_point"].copy()
            if lv == "axis":
                non_rev = base["types"] != JOINT_REVOLUTE
                point[non_rev] = o_point[non_rev]
            j["axis_point"] = point
        if lv == "static":
            extents = np.zeros(n_parts)
        elif barrier:
            r = (
                clamp_slide_roots(roots, j["types"], rec.points, dense, j["axis_dir"])
                if p.slide_clamp
                else roots
            )
            extents = roots_to_extents(r, j["types"])[:, 1]
        else:
            extents = extents_for_predicted_parts(rec.gt, dense, gt_extents, n_parts)
        if p.weak_still and lv == "none":
            extents = np.where(
                np.asarray(base["strength"]) < FIXED_STRENGTH_FLOOR, 0.0, extents
            )
        pred_pts = articulate_predicted(rec.points, dense, j, extents)
        scores = part_metrics_two_clouds(
            pred_pts,
            dense,
            gt_pts,
            rec.gt,
            p.chamfer_points,
            np.random.default_rng(p.seed),
            particulate=p.particulate_frame,
        )
        suffix = "" if len(levels) == 1 else f"_{lv}"
        for k in ("giou", "miou", "pc"):
            row[f"{k}_art{suffix}"] = scores[k]
        pred_tuple = (j["types"], j["axis_dir"], j["axis_point"])
        if particulate_available():
            t3 = table3_scores(
                rec.points, dense, pred_tuple, extents, gt_dense, *gt_t3, seed=p.seed
            )
            row[f"giou_art_t3{suffix}"] = t3["giou_t3"]
            if lv == "none":
                row["ae_t3"] = t3["ae_t3"]
                row.update(
                    particulate_scores(
                        rec.points, dense, pred_tuple, extents, gt_dense, *gt_t3
                    )
                )
        if lv == "none":
            row.update(motionanymesh_scores(dense, pred_tuple, gt_dense, gt_t3[0]))

    if len(levels) > 1:
        for k in ("giou", "miou", "pc"):
            row[f"{k}_art"] = row[f"{k}_art_none"]
    oracle_pts = articulate_with_gt_joints(
        rec.points, rec.gt, dense, rec.gt_twists, rec.gt_theta_max, rec.gt_class
    )
    oracle = part_metrics_two_clouds(
        oracle_pts,
        dense,
        gt_pts,
        rec.gt,
        p.chamfer_points,
        np.random.default_rng(p.seed),
        particulate=p.particulate_frame,
    )
    row.update({f"{k}_artgt": oracle[k] for k in ("giou", "miou")})
    row["extents"] = "barrier" if barrier else "GT"
    return row


def timing(rec: Record, p: Protocol) -> dict[str, Any]:
    del p
    return {
        "time_s": rec.seconds,
        "encode_s": rec.encode_s,
        "n_points": int(rec.gt.size),
        **{f"refine_{k}": v for k, v in rec.info.items()},
    }


def limits(rec: Record, p: Protocol) -> dict[str, Any]:
    """Evaluate barrier roots on GT parts against GT flow-unit limits."""
    del p
    dense, _ = densify_labels(rec.gt)
    n_parts = int(dense.max()) + 1
    roots, found = rec.roots
    first = np.array([np.flatnonzero(dense == k)[0] for k in range(n_parts)])

    def flat(arr):
        return np.asarray(arr, dtype=np.float64).reshape(-1)[first]

    scale, theta = flat(rec.gt_joint_scale), flat(rec.gt_theta)
    lo = (flat(rec.gt_theta_min) - theta) / scale
    hi = (flat(rec.gt_theta_max) - theta) / scale
    cls = np.asarray(rec.gt_class).reshape(-1)[first]
    out = []
    for k in np.flatnonzero(cls > 0):
        family = (
            "prism"
            if cls[k] == 1
            else ("cont" if hi[k] - lo[k] > CONTINUOUS_WIDTH else "rev")
        )
        out.append(
            [
                family,
                round(lo[k], 5),
                round(hi[k], 5),
                round(float(roots[k, 0]), 5),
                round(float(roots[k, 1]), 5),
                bool(found[k, 0]),
                bool(found[k, 1]),
            ]
        )
    return {"limits": out}


def summarize_limits(rows) -> dict[str, Any]:
    """Pool GT-part limit records per joint family (`rev`, `prism`, `cont`)."""
    parts = [q for r in rows for q in r.get("limits", [])]
    out: dict[str, Any] = {}
    for family in ("rev", "prism", "cont"):
        mine = [q for q in parts if q[0] == family]
        if not mine:
            continue
        arr = np.asarray([q[1:] for q in mine], dtype=np.float64)
        stats: dict[str, Any] = {"n": len(mine)}
        for side_idx, side in enumerate(("lo", "hi")):
            gt, pred, hit = (
                arr[:, side_idx],
                arr[:, 2 + side_idx],
                arr[:, 4 + side_idx] > 0,
            )
            stats[f"{side}_hit"] = float(hit.mean())
            stats[f"{side}_const_mae"] = float(np.abs(gt - gt.mean()).mean())
            stats[f"{side}_median_const_mae"] = float(np.abs(gt - np.median(gt)).mean())
            if hit.any():
                stats[f"{side}_mae"] = float(np.abs(pred[hit] - gt[hit]).mean())
            if hit.sum() >= 3 and pred[hit].std() > 1e-12 and gt[hit].std() > 1e-12:
                stats[f"{side}_corr"] = float(np.corrcoef(pred[hit], gt[hit])[0, 1])
        out[family] = stats
    return out


def limits_pred(rec: Record, p: Protocol) -> dict[str, Any]:
    """Record matched predicted-part limits (unclamped and slide-clamped) in flow units."""
    from src.eval.limit_pairs import gt_part_limits, limit_pairs

    if rec.roots is None or rec.gt_theta is None:
        return {}
    dense, _, pred = dense_joints(rec, p)
    roots, found = rec.roots
    gd, _ = densify_labels(rec.gt)
    gl = gt_part_limits(
        gd,
        rec.gt_twists,
        rec.gt_class,
        rec.gt_theta,
        rec.gt_theta_min,
        rec.gt_theta_max,
        rec.gt_joint_scale,
    )
    types = np.asarray(pred["types"])
    axis = np.asarray(pred["axis_dir"])
    clamped = clamp_slide_roots(roots, types, rec.points, dense, axis)
    return {
        "limit_pairs": limit_pairs(
            rec.points, gd, gl, dense, types, axis, roots[:, 0], roots[:, 1], found
        ),
        "limit_pairs_clamp": limit_pairs(
            rec.points, gd, gl, dense, types, axis, clamped[:, 0], clamped[:, 1], found
        ),
    }


METRICS = {
    "segmentation": segmentation,
    "joints": joints,
    "articulated": articulated,
    "timing": timing,
    "limits_pred": limits_pred,
}


def score(rec: Record, p: Protocol, names=None) -> dict[str, Any]:
    """Evaluate all requested metrics on `rec` and return a flat JSONL-ready dict."""
    row: dict[str, Any] = {
        "uid": rec.uid,
        "dataset": rec.dataset,
        "method": rec.name,
        "index": rec.index,
        "cloud_seed": CLOUD_SEED,
    }
    for name in names or METRICS:
        if name not in METRICS:
            raise ValueError(
                f"Unknown metric {name!r}: expected subset of {sorted(METRICS)}"
            )
        row.update(METRICS[name](rec, p))
    return row
