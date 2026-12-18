"""k-means in feature space: spherical on unit features, Euclidean otherwise."""

import numpy as np

from .base import Clusterer, ClusterResult, _l2_normalize, register, segment_sum


def _spherical_kmeans(
    feats, n_clusters, random_state, n_init=4, max_iter=100, tol=1e-6
):
    """Lloyd's algorithm on the unit sphere: cosine E-step, renormalized M-step.

    feats (N, D) unit rows. Returns (labels (N,) int64, centroids (K, D)
    float32, summed cosine objective) for the best of ``n_init`` restarts.
    """
    from sklearn.cluster import kmeans_plusplus

    n_points = feats.shape[0]
    # float64 up front: sklearn otherwise upcasts float32 in small chunks, ~2000 dot calls.
    feats64 = feats.astype(np.float64)
    best = None
    for init_idx in range(n_init):
        seed = random_state + init_idx
        centers, _ = kmeans_plusplus(feats64, n_clusters=n_clusters, random_state=seed)
        centers = _l2_normalize(np.asarray(centers, dtype=np.float32))

        labels = np.zeros(n_points, dtype=np.int64)
        prev_obj = -np.inf
        obj = -np.inf
        for _ in range(max_iter):
            similarity = feats @ centers.T
            labels = np.argmax(similarity, axis=1).astype(np.int64)
            obj = float(similarity[np.arange(n_points), labels].sum())

            sums = segment_sum(feats, labels, n_clusters)
            counts = np.bincount(labels, minlength=n_clusters)

            empty = np.flatnonzero(counts == 0)
            if empty.size:
                # Reseed empty clusters onto the worst-explained points so K holds.
                worst = np.argsort(similarity[np.arange(n_points), labels])
                for slot, point in zip(empty, worst[: empty.size]):
                    sums[slot] = feats[point]
                    counts[slot] = 1
            centers = _l2_normalize(sums / np.maximum(counts, 1)[:, None])

            # not on a reseeding iteration: its labels leave the reseeded slot empty (fewer than K clusters)
            if not empty.size and obj - prev_obj <= tol * max(abs(obj), 1.0):
                break
            prev_obj = obj
        if empty.size:
            # the last allowed iteration reseeded: one more E-step so the reseeded slot is not left empty
            similarity = feats @ centers.T
            labels = np.argmax(similarity, axis=1).astype(np.int64)
            obj = float(similarity[np.arange(n_points), labels].sum())

        if best is None or obj > best[2]:
            best = (labels, centers.astype(np.float32), obj)
    return best


@register
class KMeansClusterer(Clusterer):
    """Spherical k-means on normalized features (centroids renormalized each
    M-step, so the fixed point is the cosine optimum); sklearn KMeans otherwise."""

    name = "kmeans"

    def fit_predict(
        self,
        features,
        n_clusters,
        *,
        points=None,
        twists=None,
        random_state=0,
        normalized=True,
        n_init=4,
        max_iter=100,
        **_,
    ):
        if normalized:
            labels, centroids, objective = _spherical_kmeans(
                features, n_clusters, random_state, n_init=n_init, max_iter=max_iter
            )
            info = {"objective_cosine": objective}
        else:
            from sklearn.cluster import KMeans

            km = KMeans(
                n_clusters=n_clusters,
                n_init=n_init,
                max_iter=max_iter,
                random_state=random_state,
            )
            labels = km.fit_predict(features).astype(np.int64)
            centroids = km.cluster_centers_.astype(np.float32)
            info = {
                "objective_inertia": float(km.inertia_),
            }
        return ClusterResult(labels=labels, centroids=centroids, info=info)
