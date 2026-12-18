"""Provisional kinematic tree over clustered parts: an MST on part descriptors.

Parts are indexed by position in ``summary["part_ids"]`` (sorted unique
labels), not by label value; edges are ``(parent, child)`` index pairs.
"""

import numpy as np

from .features import to_numpy


ROOT_LARGEST = "largest"
ROOT_MIN_TWIST = "min_twist"


def select_root_index(summary, strategy):
    """Root (casing) part index: "largest" by point count, "min_twist" by smallest mean-twist norm."""
    if strategy == ROOT_LARGEST:
        return int(np.argmax(summary["counts"]))
    return int(np.argmin(np.linalg.norm(summary["twists"], axis=-1)))


def summarize_parts(points, features, twists, labels):
    """One descriptor per predicted part, over the J sorted unique labels.

    points (N, 3); features (N, C); twists (N, 6); labels (N,). Returns dict:
    ``part_ids`` (J,) int64, ``centroids`` (J, 3), ``feature_centroids``
    (J, C), ``twists`` (J, 6) means, ``counts`` (J,) int64.
    """
    points = to_numpy(points).astype(np.float32, copy=False)
    features = to_numpy(features).astype(np.float32, copy=False)
    twists = to_numpy(twists).astype(np.float32, copy=False)
    labels = to_numpy(labels).astype(np.int64, copy=False)

    part_ids = np.unique(labels)
    masks = [labels == part_id for part_id in part_ids]
    return {
        "part_ids": part_ids.astype(np.int64),
        "centroids": np.stack([points[m].mean(axis=0) for m in masks], axis=0),
        "feature_centroids": np.stack(
            [features[m].mean(axis=0) for m in masks], axis=0
        ),
        "twists": np.stack([twists[m].mean(axis=0) for m in masks], axis=0),
        "counts": np.asarray([int(m.sum()) for m in masks], dtype=np.int64),
    }


def _pairwise_norm(values):
    diff = values[:, None, :] - values[None, :, :]
    return np.linalg.norm(diff, axis=-1)


def _twist_direction_cost(twists):
    twist_norm = np.linalg.norm(twists, axis=-1, keepdims=True)
    unit = twists / np.maximum(twist_norm, 1e-8)
    return 1.0 - np.abs(unit @ unit.T)


def _minimum_spanning_tree(weights):
    """Prim MST over a dense symmetric (J, J) weight matrix -> (J-1, 2) int64 edges."""
    n = weights.shape[0]
    visited = np.zeros(n, dtype=bool)
    visited[0] = True
    edges = []
    while len(edges) < n - 1:
        best = None
        best_weight = np.inf
        candidates = np.flatnonzero(~visited)
        for src in np.flatnonzero(visited):
            costs = weights[src, candidates]
            idx = int(np.argmin(costs))
            if costs[idx] < best_weight:
                best_weight = float(costs[idx])
                best = (src, int(candidates[idx]))
        edges.append(best)
        visited[best[1]] = True
    return np.asarray(edges, dtype=np.int64).reshape(-1, 2)


def _orient_tree(edges, root):
    """Direct undirected edges away from ``root`` by BFS -> (E, 2) (parent, child)."""
    adjacency = {}
    for a, b in edges:
        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))

    directed = []
    parent = {int(root): -1}
    queue = [int(root)]
    for node in queue:
        for neighbor in adjacency.get(node, []):
            if neighbor in parent:
                continue
            parent[neighbor] = node
            directed.append((node, neighbor))
            queue.append(neighbor)
    return np.asarray(directed, dtype=np.int64).reshape(-1, 2)


def infer_kinematic_tree(
    points,
    features,
    twists,
    labels,
    geometry_weight=1.0,
    feature_weight=1.0,
    twist_weight=0.25,
    root_index=None,
    root_strategy=ROOT_MIN_TWIST,
):
    """MST over parts with weight geometry * centroid dist + feature * feature-centroid dist + twist * (1 - |cos|).

    Inputs as in :func:`summarize_parts`. Returns the summary dict plus
    ``tree_edges`` (E, 2) int64 (parent, child) oriented away from
    ``root_index`` (or :func:`select_root_index`), ``tree_edges_undirected``
    (E, 2), ``root_index`` 0-d int64 and, when J > 1, ``edge_weights`` (J, J)
    float32 with inf on the diagonal.
    """
    summary = summarize_parts(points, features, twists, labels)
    n_parts = summary["part_ids"].shape[0]
    if n_parts <= 1:
        summary["tree_edges"] = np.zeros((0, 2), dtype=np.int64)
        summary["tree_edges_undirected"] = np.zeros((0, 2), dtype=np.int64)
        summary["root_index"] = np.array(0, dtype=np.int64)
        return summary

    geom = _pairwise_norm(summary["centroids"])
    feat = _pairwise_norm(summary["feature_centroids"])
    twist = _twist_direction_cost(summary["twists"])
    weights = geometry_weight * geom + feature_weight * feat + twist_weight * twist
    np.fill_diagonal(weights, np.inf)

    undirected = _minimum_spanning_tree(weights)
    if root_index is None:
        root_index = select_root_index(summary, root_strategy)
    summary["tree_edges"] = _orient_tree(undirected, root_index)
    summary["tree_edges_undirected"] = undirected
    summary["root_index"] = np.array(root_index, dtype=np.int64)
    summary["edge_weights"] = weights.astype(np.float32)
    return summary
