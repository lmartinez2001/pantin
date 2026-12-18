"""HDBSCAN over the whitened top-k PCA space; K is a hint, not an instruction.

Module name carries a trailing underscore so it cannot shadow the ``hdbscan`` package.
"""

import numpy as np

from .base import (
    Clusterer,
    ClusterResult,
    densify_labels,
    label_centroids,
    nearest_centroid_labels,
    register,
    whitened_pca,
)


@register
class HDBSCANClusterer(Clusterer):
    """Density clustering with its own K; noise points (-1) take the nearest
    recovered centroid in the whitened space, and no cluster at all -> one label."""

    name = "hdbscan"

    def fit_predict(
        self,
        features,
        n_clusters,
        *,
        points=None,
        twists=None,
        random_state=0,
        normalized=True,
        min_cluster_size=None,
        min_samples=None,
        pca_variance=0.98,
        pca_dim=None,
        pca_max_dim=32,
        **_,
    ):
        import hdbscan

        n_points = features.shape[0]
        if min_cluster_size is None:
            min_cluster_size = max(20, n_points // 100)
        min_cluster_size = max(2, min(min_cluster_size, n_points))

        projected, pca_info = whitened_pca(
            features,
            pca_variance=pca_variance,
            pca_dim=pca_dim,
            pca_max_dim=pca_max_dim,
        )
        raw = (
            hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples,
                core_dist_n_jobs=-1,
            )
            .fit_predict(projected)
            .astype(np.int64)
        )

        noise = raw < 0
        noise_fraction = float(noise.mean())
        if noise.all():
            labels = np.zeros(n_points, dtype=np.int64)
        else:
            labels, _ = densify_labels(np.where(noise, raw.max() + 1, raw))
            if noise.any():
                recovered = int(np.unique(raw[~noise]).size)
                dense = labels[~noise]
                centroids = label_centroids(projected[~noise], dense, recovered)
                labels[noise] = nearest_centroid_labels(projected[noise], centroids)
                labels, _ = densify_labels(labels)

        n_final = int(np.unique(labels).size)
        info = {
            "min_cluster_size": min_cluster_size,
            "noise_fraction": noise_fraction,
            "n_clusters_recovered": n_final,
            **pca_info,
        }
        return ClusterResult(
            labels=labels,
            centroids=label_centroids(features, labels, n_final),
            info=info,
        )
