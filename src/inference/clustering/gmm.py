"""Full-covariance Gaussian mixture on a whitened top-k PCA of the features.

Not registered as a ``method=``; graph_cut and pearl use it for their unaries.
"""

import numpy as np

from .base import Clusterer, ClusterResult, label_centroids, whitened_pca


class GMMClusterer(Clusterer):
    """features (N, D) -> ClusterResult with responsibilities (N, K) and
    centroids (K, D) in the input space."""

    name = "gmm"

    def fit_predict(
        self,
        features,
        n_clusters,
        *,
        points=None,
        twists=None,
        random_state=0,
        normalized=True,
        pca_variance=0.98,
        pca_dim=None,
        pca_max_dim=32,
        n_init=3,
        max_iter=200,
        reg_covar=1e-4,
        **_,
    ):
        from sklearn.mixture import GaussianMixture

        projected, pca_info = whitened_pca(
            features,
            pca_variance=pca_variance,
            pca_dim=pca_dim,
            pca_max_dim=pca_max_dim,
        )

        model = GaussianMixture(
            n_components=n_clusters,
            covariance_type="full",
            n_init=n_init,
            max_iter=max_iter,
            reg_covar=reg_covar,
            random_state=random_state,
        ).fit(projected)

        responsibilities = model.predict_proba(projected).astype(np.float32)
        labels = np.argmax(responsibilities, axis=1).astype(np.int64)

        info = {
            "converged": bool(model.converged_),
            "log_likelihood": float(model.score(projected)),
            **pca_info,
        }
        return ClusterResult(
            labels=labels,
            responsibilities=responsibilities,
            centroids=label_centroids(features, labels, n_clusters),
            info=info,
        )
