"""Potts MRF refinement of a feature clustering over a kNN graph.

    E(l) = sum_p -log r_p(l_p) + sum_(p,q) w_pq [l_p != l_q] (+ label costs)

minimized by alpha-expansion (Boykov-Kolmogorov maxflow via PyMaxflow).
``pearl`` and ``rigid`` reuse the solver with their own data terms.
"""

import numpy as np

from .base import (
    Clusterer,
    ClusterResult,
    densify_labels,
    knn_graph,
    label_centroids,
    register,
)

# Floor before -log so no unary is infinite (caps a point's evidence at ~13.8 nats).
_PROB_FLOOR = 1e-6


def unaries_from_responsibilities(responsibilities):
    """Responsibilities (N, K) -> (N, K) float64 negative log, floored."""
    resp = np.asarray(responsibilities, dtype=np.float64)
    return -np.log(np.clip(resp, _PROB_FLOOR, 1.0))


def _edge_sq_dist(values, edges, chunk=1 << 16):
    """Squared difference across each edge of values (N, D) float32 -> (E,) float64, in edge chunks: the
    (E, D) gathers of all edges at once peak near 2 GB at 100k points (row sums do not depend on the chunk)."""
    out = np.empty(len(edges), dtype=np.float32)
    for start in range(
        0, len(edges), chunk
    ):  # chunked for memory; each chunk is one vectorized gather
        e = edges[start : start + chunk]
        out[start : start + chunk] = np.square(values[e[:, 0]] - values[e[:, 1]]).sum(
            axis=1
        )
    return out.astype(np.float64)


def contrast_sensitive_weights(
    edges, features, twists=None, w0=1.0, sigma_feature=None, sigma_twist=None
):
    """Potts edge weights w0 * exp(-d_feat / 2 sigma_f^2) * exp(-d_twist / 2 sigma_t^2)
    over edges (E, 2); each sigma defaults to the root median squared edge
    difference. Returns (weights (E,) float64, info)."""
    d_feat = _edge_sq_dist(np.asarray(features, dtype=np.float32), edges)

    if sigma_feature is None:
        median = float(np.median(d_feat)) if d_feat.size else 1.0
        sigma_feature = float(np.sqrt(max(median, 1e-12)))
    weights = w0 * np.exp(-d_feat / (2.0 * max(sigma_feature, 1e-8) ** 2))
    info = {"sigma_feature": float(sigma_feature), "sigma_twist": None}

    if twists is not None:
        d_tw = _edge_sq_dist(np.asarray(twists, dtype=np.float32), edges)
        if sigma_twist is None:
            median = float(np.median(d_tw)) if d_tw.size else 1.0
            sigma_twist = float(np.sqrt(max(median, 1e-12)))
        weights = weights * np.exp(-d_tw / (2.0 * max(sigma_twist, 1e-8) ** 2))
        info["sigma_twist"] = float(sigma_twist)

    return weights, info


def mrf_energy(labels, unaries, edges, weights, label_costs=None):
    """Data + Potts smoothness + label costs (charged once per label present)."""
    labels = np.asarray(labels, dtype=np.int64)
    # float64 sums: at 100k points float32 rounding breaks the monotonicity checks.
    data = float(unaries[np.arange(labels.size), labels].sum(dtype=np.float64))
    smooth = (
        float(weights[labels[edges[:, 0]] != labels[edges[:, 1]]].sum(dtype=np.float64))
        if edges.size
        else 0.0
    )
    total = data + smooth
    if label_costs is not None:
        active = np.unique(labels)
        total += float(np.asarray(label_costs, dtype=np.float64)[active].sum())
    return total


def _expansion_move(alpha, labels, unaries, edges, weights, label_costs, inf):
    """One alpha-expansion move as a binary s-t min-cut -> (N,) int64.

    x_p = 1 means "take alpha". PyMaxflow's ``add_tedge(p, cap_source,
    cap_sink)`` charges cap_source when p ends on the sink side, so cap_source
    is the cost of x_p = 1 and ``get_grid_segments`` is True for x_p = 1.
    Pairwise: E = A + (C-A) x_p + (D-C) x_q + (B+C-A-D) x_p' x_q, the last
    coefficient a single directed edge p -> q (submodular for Potts).
    Label costs follow Delong et al.: one auxiliary node per affected label.
    """
    import maxflow

    n_points = labels.size
    graph = maxflow.Graph[float]()
    node_ids = graph.add_nodes(n_points)

    src = unaries[:, alpha].astype(np.float64, copy=True)
    snk = unaries[np.arange(n_points), labels].astype(np.float64, copy=True)
    fixed = labels == alpha
    snk[fixed] = inf

    if edges.size:
        p, q = edges[:, 0], edges[:, 1]
        differ = labels[p] != labels[q]
        a = weights * differ
        b = weights * (labels[p] != alpha)
        c = weights * (labels[q] != alpha)
        src += np.bincount(p, c - a, n_points) - np.bincount(q, c, n_points)
        cap = b + c - a
        np.maximum(cap, 0.0, out=cap)

    # A negative cost of x=1 is the same energy as a positive cost of x=0.
    neg = src < 0
    snk[neg] -= src[neg]
    src[neg] = 0.0
    graph.add_grid_tedges(node_ids, src, snk)
    if edges.size:
        graph.add_edges(edges[:, 0], edges[:, 1], cap, np.zeros_like(cap))

    if label_costs is not None:
        live = np.unique(labels)
        h_alpha = float(label_costs[alpha])
        if h_alpha > 0 and alpha not in live:
            y = int(graph.add_nodes(1)[0])
            graph.add_tedge(y, h_alpha, 0.0)
            movable = np.flatnonzero(~fixed)
            if movable.size:
                graph.add_edges(
                    np.full(movable.size, y, dtype=np.int64),
                    movable,
                    np.full(movable.size, inf),
                    np.zeros(movable.size),
                )
        for lab in live:
            h = float(label_costs[lab])
            if lab == alpha or h <= 0:
                continue
            holders = np.flatnonzero(labels == lab)
            z = int(graph.add_nodes(1)[0])
            # z = 1 means label ``lab`` died; keeping it costs h.
            graph.add_tedge(z, 0.0, h)
            graph.add_edges(
                holders,
                np.full(holders.size, z, dtype=np.int64),
                np.full(holders.size, inf),
                np.zeros(holders.size),
            )

    graph.maxflow()
    take_alpha = graph.get_grid_segments(node_ids)
    out = labels.copy()
    out[take_alpha] = alpha
    return out


def minimize_mrf(
    unaries,
    edges,
    weights,
    init_labels,
    label_costs=None,
    max_cycles=2,
    random_state=0,
):
    """Minimize the Potts MRF from ``init_labels`` (N,) in 0..K-1 by alpha-expansion.

    Every move is verified against ``mrf_energy``, so the trace is non-increasing.
    Returns (labels (N,) int64, energy trace).
    """
    labels = np.asarray(init_labels, dtype=np.int64).copy()
    unaries = np.asarray(unaries, dtype=np.float64)
    n_labels = unaries.shape[1]

    energy = mrf_energy(labels, unaries, edges, weights, label_costs)
    trace = [energy]
    rng = np.random.default_rng(random_state)
    # "Infinite" capacity sized to one node's worth of energy, not the total:
    # a global bound (~1e8) would lose the O(1) capacities it is summed with.
    n_points = unaries.shape[0]
    degree = np.zeros(n_points, dtype=np.float64)
    if edges.size:
        degree = np.bincount(edges[:, 0], weights, n_points) + np.bincount(
            edges[:, 1], weights, n_points
        )
    inf = 10.0 * (
        1.0
        + float(np.abs(unaries).max())
        + float(degree.max() if degree.size else 0.0)
        + (float(np.max(label_costs)) if label_costs is not None else 0.0)
    )

    for _ in range(max_cycles):
        improved = False
        for alpha in rng.permutation(n_labels):
            candidate = _expansion_move(
                int(alpha), labels, unaries, edges, weights, label_costs, inf
            )
            new_energy = mrf_energy(candidate, unaries, edges, weights, label_costs)
            if new_energy < energy - 1e-9:
                labels, energy = candidate, new_energy
                trace.append(energy)
                improved = True
        if not improved:
            break

    return labels, trace


@register
class GraphCutClusterer(Clusterer):
    """GMM unaries + contrast-sensitive Potts over the point kNN graph, minimized
    by alpha-expansion. lambda_smooth=0 reproduces the GMM labels."""

    name = "graph_cut"

    def fit_predict(
        self,
        features,
        n_clusters,
        *,
        points=None,
        twists=None,
        random_state=0,
        normalized=True,
        lambda_smooth=1.0,
        knn=10,
        max_cycles=2,
        sigma_feature=None,
        sigma_twist=None,
        init_result=None,
        **gmm_kwargs,
    ):
        from .gmm import GMMClusterer

        if init_result is None:
            init_result = GMMClusterer().fit_predict(
                features,
                n_clusters,
                random_state=random_state,
                normalized=normalized,
                **gmm_kwargs,
            )

        unaries = unaries_from_responsibilities(init_result.responsibilities)
        edges, graph_info = knn_graph(points, k=knn)
        weights, kernel_info = contrast_sensitive_weights(
            edges,
            features,
            twists=twists,
            w0=lambda_smooth,
            sigma_feature=sigma_feature,
            sigma_twist=sigma_twist,
        )

        refined, trace = minimize_mrf(
            unaries,
            edges,
            weights,
            init_result.labels,
            max_cycles=max_cycles,
            random_state=random_state,
        )
        # Compared before densifying: both labelings share the GMM's indexing.
        moved = float((refined != init_result.labels).mean())
        labels, _ = densify_labels(refined)
        n_final = int(np.unique(labels).size)

        info = {
            "lambda_smooth": float(lambda_smooth),
            "energy_trace": [float(e) for e in trace],
            "energy_start": float(trace[0]),
            "energy_final": float(trace[-1]),
            "init_method": init_result.info.get("method", "gmm"),
            "moved_fraction": moved,
            **graph_info,
            **kernel_info,
        }
        return ClusterResult(
            labels=labels,
            centroids=label_centroids(features, labels, n_final),
            info=info,
        )
