"""The kinematic tree of the TRUE parts read from the features: one "gt_tree" row per object.

The tree is src.inference.kinematic_tree's MST over part descriptors, built on the GT parts so the segmentation
does not enter. Scored per part: the predicted parent against the GT parent with the GT root given (the edge
cost as the pipeline sets it, and features alone, the term the hierarchical InfoNCE margin shapes); per object:
the min-twist root rule and the Spearman correlation of feature-centroid distance with tree distance. Depth
counts movable joints from the root (the dataset's kinematic_distance); a part at depth >= 2 is where a
tree-blind feature space can no longer guess its parent as the root.
"""

import numpy as np

from src.inference.features import l2_normalize
from src.inference.kinematic_tree import (
    ROOT_MIN_TWIST,
    infer_kinematic_tree,
    select_root_index,
)


def gt_tree(gt, link_names, parent_link, link_part_ids, root_link, kinematic_distance):
    """parts (J,) sorted GT part ids (link indices), parent (J,) position in parts of each part's parent part
    (-1 on the root, or when the parent part has no point in the cloud), depth (J,) movable joints from the root."""
    parts = np.unique(gt)
    idx = {n: i for i, n in enumerate(link_names)}
    pos = {int(p): j for j, p in enumerate(parts)}
    parent = np.array(
        [pos.get(link_part_ids[idx[parent_link[p]]], -1) if parent_link[p] else -1 for p in parts],
        dtype=np.int64,
    )  # fmt: skip
    depth = np.asarray(kinematic_distance)[idx[root_link], parts].astype(np.int64)
    return parts, parent, depth


def _parents(edges, n):
    out = np.full(n, -1, dtype=np.int64)
    out[edges[:, 1]] = edges[:, 0]
    return out


def tree_row(points, features, twists, gt, topology) -> dict:
    """points (N, 3), features (N, C), twists (N, 6), gt (N,); topology: the sample's link_names, parent_link,
    link_part_ids, root_link, kinematic_distance. Per-part lists follow the sorted GT part ids."""
    parts, parent, depth = gt_tree(gt, *(topology[k] for k in ("link_names", "parent_link", "link_part_ids", "root_link", "kinematic_distance")))  # fmt: skip
    row = {"depth": depth.tolist(), "gt_parent": parent.tolist()}
    roots = np.flatnonzero(depth == 0)
    if (
        roots.size != 1
    ):  # the root part has no point in the cloud: no rooted tree to compare
        return {**row, "skipped": "root part absent"}
    root = int(roots[0])
    f = l2_normalize(features)  # (N, C), cosine geometry of InfoNCE
    for key, w in (
        ("default", {}),
        ("feat", {"geometry_weight": 0.0, "twist_weight": 0.0}),
    ):
        t = infer_kinematic_tree(points, f, twists, gt, root_index=root, **w)
        row["parent_" + key] = _parents(t["tree_edges"], len(parts)).tolist()
    row["root_ok"] = bool(select_root_index(t, ROOT_MIN_TWIST) == root)
    if len(parts) >= 3:
        iu = np.triu_indices(len(parts), 1)
        kd = np.asarray(topology["kinematic_distance"])[parts][:, parts][
            iu
        ]  # (J (J - 1) / 2,)
        fd = np.linalg.norm(
            t["feature_centroids"][:, None] - t["feature_centroids"][None], axis=-1
        )[iu]
        ok = kd >= 0
        if np.unique(kd[ok]).size > 1:
            from scipy.stats import spearmanr

            row["tree_corr"] = float(spearmanr(fd[ok], kd[ok])[0])
    return row


def summarize_tree(rows) -> dict:
    """Pooled parent accuracy over the parts whose GT parent is in the cloud, by depth (1, >= 2, all), for both
    edge costs; the min-twist root accuracy; the mean tree-distance correlation."""
    rows = [r for r in rows if "skipped" not in r]
    depth = np.concatenate([r["depth"] for r in rows]).astype(np.int64)
    gt = np.concatenate([r["gt_parent"] for r in rows]).astype(np.int64)
    scored = gt >= 0
    s = {"objects": len(rows), "objects_deep": sum(max(r["depth"]) >= 2 for r in rows)}
    for name, sel in (("d1", depth == 1), ("deep", depth >= 2), ("all", depth >= 1)):
        m = scored & sel
        s[f"n_{name}"] = int(m.sum())
        for key in ("default", "feat"):
            pred = np.concatenate([r["parent_" + key] for r in rows]).astype(np.int64)
            s[f"parent_{key}_{name}"] = float((pred[m] == gt[m]).mean()) if m.any() else float("nan")  # fmt: skip
    s["root_acc"] = float(np.mean([r["root_ok"] for r in rows]))
    c = [r["tree_corr"] for r in rows if "tree_corr" in r]
    s["tree_corr_mean"] = float(np.mean(c)) if c else float("nan")
    return s
