"""PEARL: each part is one screw; alternate alpha-expansion with label costs and
per-part screw refits under one energy (Isack & Boykov 2012, Delong et al. 2012).

    E(l, theta) = sum_p ||xi_p - xi_{l_p}(x_p)||^2 + w_feat * (-log r_p(l_p))
                + sum_(p,q) w_pq [l_p != l_q] + sum_L h [L is used]

K is an output: ``n_clusters`` only sizes the proposal pool.
"""

import numpy as np

from ...screw import fit_screw, point_reductions, screw_residuals
from .base import (
    Clusterer,
    ClusterResult,
    densify_labels,
    knn_graph,
    label_centroids,
    register,
)
from .graph_cut import (
    contrast_sensitive_weights,
    minimize_mrf,
    mrf_energy,
    unaries_from_responsibilities,
)


@register
class PearlClusterer(Clusterer):
    """Alternating screw fitting and alpha-expansion with label costs from an
    over-segmented GMM proposal pool; label_cost=0 gives a fixed-K method."""

    name = "pearl"

    def fit_predict(
        self,
        features,
        n_clusters,
        *,
        points=None,
        twists=None,
        random_state=0,
        normalized=True,
        label_cost=None,
        oversegment=2,
        twist_weight=1.0,
        feature_weight=0.1,
        lambda_smooth=1.0,
        knn=10,
        max_iters=10,
        init_result=None,
        **gmm_kwargs,
    ):
        from .gmm import GMMClusterer

        n_points = features.shape[0]
        omega, moment = point_reductions(twists, points)

        n_models = min(max(1, oversegment * n_clusters), n_points)
        if init_result is None:
            init_result = GMMClusterer().fit_predict(
                features,
                n_models,
                random_state=random_state,
                normalized=normalized,
                **gmm_kwargs,
            )
        n_models = init_result.responsibilities.shape[1]
        labels = np.asarray(init_result.labels, dtype=np.int64).copy()

        feature_unary = feature_weight * unaries_from_responsibilities(
            init_result.responsibilities
        )
        # One scale for the whole run so energies are comparable across iterations.
        twist_scale = float(
            np.mean(
                np.einsum("ij,ij->i", omega, omega)
                + np.einsum("ij,ij->i", moment, moment)
            )
        )
        twist_scale = max(twist_scale, 1e-8)

        edges, graph_info = knn_graph(points, k=knn)
        weights, kernel_info = contrast_sensitive_weights(
            edges, features, twists=twists, w0=lambda_smooth
        )

        if label_cost is None:
            label_cost = 0.02 * n_points
        label_cost = float(label_cost)
        label_costs = (
            np.full(n_models, label_cost, dtype=np.float64) if label_cost > 0 else None
        )

        def data_term(models):
            return (twist_weight / twist_scale) * screw_residuals(
                points, omega, moment, models
            ) + feature_unary

        def refit(current, models):
            # A label with no inliers keeps its screw: zeroing it would swap in
            # the null screw, which the casing finds attractive.
            for lab in np.unique(current):
                mask = current == lab
                models[lab] = fit_screw(points[mask], omega[mask], moment[mask])
            return models

        models = refit(labels, np.zeros((n_models, 6), dtype=np.float32))
        unaries = data_term(models)
        energy = mrf_energy(labels, unaries, edges, weights, label_costs)
        trace = [energy]

        for _ in range(max_iters):
            labels, move_trace = minimize_mrf(
                unaries,
                edges,
                weights,
                labels,
                label_costs=label_costs,
                max_cycles=1,
                random_state=random_state,
            )
            trace.extend(move_trace[1:])

            models = refit(labels, models)
            unaries = data_term(models)
            new_energy = mrf_energy(labels, unaries, edges, weights, label_costs)
            trace.append(new_energy)
            if new_energy > energy + 1e-6 * max(abs(energy), 1.0):
                raise AssertionError(
                    f"PEARL energy increased ({energy:.6f} -> {new_energy:.6f})"
                )
            if energy - new_energy <= 1e-6 * max(abs(energy), 1.0):
                energy = new_energy
                break
            energy = new_energy

        survivors = np.unique(labels)
        dense, original = densify_labels(labels)
        n_final = int(original.size)

        info = {
            "energy_trace": [float(e) for e in trace],
            "energy_start": float(trace[0]),
            "energy_final": float(trace[-1]),
            "label_cost": label_cost,
            "n_models_proposed": int(n_models),
            "n_models_final": n_final,
            "twist_scale": twist_scale,
            "lambda_smooth": float(lambda_smooth),
            "part_screws": models[survivors].tolist(),
            **graph_info,
            **kernel_info,
        }
        return ClusterResult(
            labels=dense,
            centroids=label_centroids(features, dense, n_final),
            info=info,
        )
