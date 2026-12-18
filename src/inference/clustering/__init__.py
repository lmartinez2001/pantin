"""Part-segmentation clusterers behind one dispatcher; see ``base`` for the interface."""

from .base import (
    Clusterer,
    ClusterResult,
    available_methods,
    cluster_features_full,
    get_clusterer,
    knn_graph,
    label_centroids,
    nearest_centroid_labels,
    register,
    whitened_pca,
)

__all__ = [
    "Clusterer",
    "ClusterResult",
    "available_methods",
    "cluster_features_full",
    "get_clusterer",
    "knn_graph",
    "label_centroids",
    "nearest_centroid_labels",
    "register",
    "whitened_pca",
]
