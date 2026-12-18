"""Fixed-K part discovery under the rigid-body prior: one screw per part.

    E = sum_p [ w_feat * (1 - f_p . c_{l_p}) + w_twist * r(x_p, xi_{l_p}) / s ]
      + sum_(p,q) w_pq [ l_p != l_q ]

r from src.screw.screw_residuals, s the cloud's mean squared twist magnitude.
Initialized from spherical k-means; an emptied label is reseeded rather than
allowed to die. twist_weight=0 is spherical k-means plus a Potts smoother.
"""

import numpy as np

from ...screw import fit_screw, point_reductions, screw_residuals
from .base import (
    Clusterer,
    ClusterResult,
    _l2_normalize,
    densify_labels,
    knn_graph,
    label_centroids,
    register,
)
from .field_reliability import part_field_stats, split_screw_residuals
from .graph_cut import contrast_sensitive_weights, minimize_mrf, mrf_energy
from .kmeans import _spherical_kmeans


def _feature_centroids(features, labels, n_clusters, normalized):
    """Per-part feature centroids (K, D), renormalized when the features are unit."""
    cents = label_centroids(features, labels, n_clusters)
    return _l2_normalize(cents) if normalized else cents


@register
class RigidScrewClusterer(Clusterer):
    """Alternating screw fitting and alpha-expansion at fixed K.

    adaptive_fields weights each part's resultant/moment residuals by their
    per-part precision (IRLS-shaped, so no cross-iteration monotonicity check).
    """

    name = "rigid"

    def fit_predict(
        self,
        features,
        n_clusters,
        *,
        points=None,
        twists=None,
        random_state=0,
        normalized=True,
        twist_weight=1.0,
        feature_weight=1.0,
        lambda_smooth=1.0,
        knn=10,
        max_iters=8,
        n_init=4,
        kmeans_max_iter=100,
        adaptive_fields=False,
        record_trace=False,
        kmeans_labels=None,
        edges=None,
        **_,
    ):
        """kmeans_labels (N,): the spherical k-means labels of these features at this seed, n_init and
        kmeans_max_iter, when the caller already holds them (the init is then skipped, bit-identically); edges
        (E, 2): the knn_graph(points, knn) edges when the caller already holds them."""
        omega, moment = point_reductions(twists, points)

        if kmeans_labels is not None:
            labels = np.asarray(kmeans_labels, dtype=np.int64).copy()
        elif normalized:
            labels, _, _ = _spherical_kmeans(
                features,
                n_clusters,
                random_state,
                n_init=n_init,
                max_iter=kmeans_max_iter,
            )
        else:
            from sklearn.cluster import KMeans

            labels = (
                KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state)
                .fit_predict(features)
                .astype(np.int64)
            )
        init_labels = labels.copy()
        label_trace = [labels.copy()] if record_trace else None

        # One scale for the whole run so energies are comparable across iterations.
        twist_scale = float(
            np.mean(
                np.einsum("ij,ij->i", omega, omega)
                + np.einsum("ij,ij->i", moment, moment)
            )
        )
        twist_scale = max(twist_scale, 1e-8)

        if edges is None:
            edges, graph_info = knn_graph(points, k=knn)
        else:  # the caller's graph at this k (shared with the spatial stage)
            graph_info = {
                "knn_backend": "shared",
                "k": knn,
                "n_edges": int(edges.shape[0]),
            }
        weights, kernel_info = contrast_sensitive_weights(
            edges, features, twists=twists, w0=lambda_smooth
        )

        def estimate(current):
            """-> (centroids (K, D), screws (K, 6), per-part field sigmas or None)."""
            cents = _feature_centroids(features, current, n_clusters, normalized)
            if adaptive_fields:
                models, sig_o, sig_m, _ = part_field_stats(
                    points, omega, moment, current, n_clusters
                )
                return cents, models, (sig_o, sig_m)
            models = np.zeros((n_clusters, 6), dtype=np.float32)
            for lab in range(n_clusters):
                mask = current == lab
                if not mask.any():
                    continue
                models[lab] = fit_screw(points[mask], omega[mask], moment[mask])
            return cents, models, None

        def data_term(cents, models, field_sigmas):
            """Unaries (N, K) float64: cosine distance plus scaled screw residual."""
            unary = feature_weight * (1.0 - features @ cents.T)
            if twist_weight == 0.0:
                return np.asarray(unary, dtype=np.float64)
            if field_sigmas is not None:
                sig_o, sig_m = field_sigmas
                res_o, res_m = split_screw_residuals(points, omega, moment, models)
                # Per-part split between the two fields (summing to 2) on top of
                # the run-constant global scale, so twist_weight's balance holds.
                total = sig_o + sig_m
                w_o = (sig_m / total) * 2.0
                w_m = (sig_o / total) * 2.0
                screw = res_o * w_o[None, :] + res_m * w_m[None, :]
                unary = unary + (twist_weight / twist_scale) * screw
            else:
                unary = unary + (twist_weight / twist_scale) * screw_residuals(
                    points, omega, moment, models
                )
            return np.asarray(unary, dtype=np.float64)

        def reseed(current, unaries):
            """Give every empty label a worst-explained point -> (labels, n reseeded)."""
            counts = np.bincount(current, minlength=n_clusters)
            empty = np.flatnonzero(counts == 0)
            if not empty.size:
                return current, 0
            current = current.copy()
            cost = unaries[np.arange(current.size), current]
            order = np.argsort(-cost)
            taken = 0
            for lab in empty:
                for idx in order[taken:]:
                    taken += 1
                    if counts[current[idx]] > 1:  # never empty the point's own label
                        counts[current[idx]] -= 1
                        counts[lab] += 1
                        current[idx] = lab
                        break
            return current, int(empty.size)

        cents, models, field_sigmas = estimate(labels)
        unaries = data_term(cents, models, field_sigmas)
        energy = mrf_energy(labels, unaries, edges, weights)
        trace = [energy]
        reseeded = 0
        iters = 0

        for iters in range(1, max_iters + 1):
            labels, move_trace = minimize_mrf(
                unaries, edges, weights, labels, max_cycles=1, random_state=random_state
            )
            trace.extend(move_trace[1:])

            labels, n_reseeded = reseed(labels, unaries)
            reseeded += n_reseeded
            if record_trace:
                label_trace.append(labels.copy())

            cents, models, field_sigmas = estimate(labels)
            unaries = data_term(cents, models, field_sigmas)
            new_energy = mrf_energy(labels, unaries, edges, weights)
            trace.append(new_energy)
            # Tolerance grows like sqrt(n_terms) * eps32: the float32-rounded
            # per-point and per-edge terms exceed a fixed 1e-6 band at 100k points.
            n_terms = labels.size + edges.shape[0]
            tol = max(1e-6, float(np.finfo(np.float32).eps) * np.sqrt(n_terms)) * max(
                abs(energy), 1.0
            )
            # Reseeding may raise the energy on purpose; adaptive_fields changes
            # the objective between iterations. Otherwise the loop is monotone.
            if n_reseeded == 0 and not adaptive_fields and new_energy > energy + tol:
                raise AssertionError(
                    f"rigid energy increased ({energy:.6f} -> {new_energy:.6f})"
                )
            if abs(energy - new_energy) <= tol:
                energy = new_energy
                break
            energy = new_energy

        moved = float(np.mean(labels != init_labels))
        dense, _ = densify_labels(labels)
        n_final = int(np.unique(dense).size)
        info = {
            "energy_trace": [float(e) for e in trace],
            "energy_start": float(trace[0]),
            "energy_final": float(trace[-1]),
            "iters": int(iters),
            "twist_scale": twist_scale,
            "twist_weight": float(twist_weight),
            "feature_weight": float(feature_weight),
            "lambda_smooth": float(lambda_smooth),
            "labels_reseeded": int(reseeded),
            "moved_from_init": moved,
            "n_clusters_recovered": n_final,
            "part_screws": models.tolist(),
            **graph_info,
            **kernel_info,
        }
        if record_trace:
            info["trace"] = label_trace
        return ClusterResult(
            labels=dense,
            centroids=label_centroids(features, dense, n_final),
            info=info,
        )
