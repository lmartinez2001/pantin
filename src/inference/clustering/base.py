"""Clusterer interface, registry, dispatchers and the numerics the methods share."""

import abc
import inspect
import time
from dataclasses import dataclass, field

import numpy as np

from ..features import l2_normalize, to_numpy

_l2_normalize = l2_normalize


@dataclass
class ClusterResult:
    """labels (N,) int64 dense in 0..K-1; responsibilities (N, K) or None;
    centroids (K, D) in the space the dispatcher was handed; info diagnostics."""

    labels: np.ndarray
    responsibilities: np.ndarray | None = None
    centroids: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    @property
    def n_recovered(self):
        return int(np.unique(self.labels).size)


class Clusterer(abc.ABC):
    """Per-point fields -> part labels. ``name`` is the ``method=`` string."""

    name = ""

    @abc.abstractmethod
    def fit_predict(
        self,
        features,
        n_clusters,
        *,
        points=None,
        twists=None,
        random_state=0,
        normalized=True,
        **method_kwargs,
    ):
        """features (N, D), points (N, 3), twists (N, 6) [angular | linear] -> ClusterResult."""
        raise NotImplementedError


_REGISTRY = {}
_LOADED = False


def register(cls):
    _REGISTRY[cls.name] = cls
    return cls


def _load_methods():
    # Deferred: every algorithm module imports ``base``. gmm stays unregistered
    # (graph_cut and pearl instantiate it directly for their unaries).
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    from . import graph_cut, hdbscan_, kfree, kmeans, pearl, rigid  # noqa: F401


def available_methods():
    _load_methods()
    return tuple(sorted(_REGISTRY))


def get_clusterer(method):
    _load_methods()
    key = method.lower()
    if key not in _REGISTRY:
        raise ValueError(f"Unsupported clustering method: {method}")
    return _REGISTRY[key]()


def cluster_features_full(
    features,
    n_clusters,
    normalize=True,
    method="kmeans",
    random_state=0,
    points=None,
    twists=None,
    **method_kwargs,
):
    """Cluster features (N, D) into parts; points (N, 3) / twists (N, 6) for the
    geometry-aware methods. Returns the full ClusterResult."""
    clusterer = get_clusterer(method)
    unknown = set(method_kwargs) - set(inspect.signature(clusterer.fit_predict).parameters)  # fmt: skip
    if unknown:  # the clusterers accept **_ for the shared keyword set, so a typo would score the defaults
        raise TypeError(f"{method}: unknown keyword(s) {sorted(unknown)}")
    # C-contiguous once: a strided view (the encoder's channel slice) is re-copied by every sparse product
    feats = np.ascontiguousarray(to_numpy(features), dtype=np.float32)
    n_clusters = int(n_clusters)
    pts = None if points is None else to_numpy(points).astype(np.float32, copy=False)
    tw = None if twists is None else to_numpy(twists).astype(np.float32, copy=False)

    if normalize:
        feats = _l2_normalize(feats)

    t0 = time.perf_counter()
    result = clusterer.fit_predict(
        feats,
        n_clusters,
        points=pts,
        twists=tw,
        random_state=random_state,
        normalized=normalize,
        **method_kwargs,
    )
    elapsed = time.perf_counter() - t0

    result.info.setdefault("method", clusterer.name)
    result.info.setdefault("n_clusters_requested", n_clusters)
    result.info.setdefault("n_clusters_recovered", result.n_recovered)
    result.info["time_s"] = float(elapsed)
    return result


def nearest_centroid_labels(features, centroids):
    """Label features (N, D) by the nearest of centroids (K, D) -> (N,) int64."""
    feats = to_numpy(features).astype(np.float32, copy=False)
    cents = to_numpy(centroids).astype(np.float32, copy=False)
    # Looped over K to keep peak memory at O(N*K), not O(N*K*D).
    dist = np.empty((feats.shape[0], cents.shape[0]), dtype=np.float32)
    for j in range(cents.shape[0]):
        dist[:, j] = np.square(feats - cents[j]).sum(axis=1)
    return np.argmin(dist, axis=1).astype(np.int64)


def segment_sum(values, labels, n_segments):
    """Per-label sums of values (N, D) under labels (N,) in 0..n_segments-1 -> (n_segments, D)
    in values' dtype (a sparse one-hot product; np.add.at is unbuffered and ~50x slower)."""
    from scipy import sparse

    labels = np.asarray(labels, dtype=np.int64)
    # the CSR directly: each label's points in ascending index order, the order the COO conversion's sort gave
    order = np.argsort(labels, kind="stable")
    indptr = np.zeros(n_segments + 1, dtype=np.int64)
    indptr[1:] = np.cumsum(np.bincount(labels, minlength=n_segments))
    onehot = sparse.csr_matrix(
        (np.ones(labels.size, dtype=values.dtype), order, indptr),
        shape=(n_segments, labels.size),
    )
    return np.asarray(onehot @ np.ascontiguousarray(values))


def label_centroids(features, labels, n_clusters):
    """Per-label means of features (N, D) under labels (N,) in 0..K-1 -> (K, D); empty labels get zeros."""
    feats = np.asarray(features, dtype=np.float32)
    sums = segment_sum(feats.astype(np.float64), labels, n_clusters)
    counts = np.bincount(labels, minlength=n_clusters).astype(np.float64)
    return (sums / np.maximum(counts, 1.0)[:, None]).astype(np.float32)


def densify_labels(labels):
    """Relabel (N,) labels to a gapless 0..K-1 range -> (labels int64, original ids (K,) sorted)."""
    labels = np.asarray(labels, dtype=np.int64)
    original = np.unique(labels)
    remap = np.full(int(original.max()) + 1, -1, dtype=np.int64)
    remap[original] = np.arange(original.size, dtype=np.int64)
    return remap[labels], original


def _symmetric_edges(idx):
    """Neighbour lists idx (N, k + 1) incl. self -> (E, 2) int64 edges, lo < hi, unique, lexicographic."""
    n = idx.shape[0]
    src = np.repeat(np.arange(n, dtype=np.int64), idx.shape[1])
    dst = idx.reshape(-1).astype(np.int64)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    lo = np.minimum(src, dst)
    hi = np.maximum(src, dst)
    key = np.unique(lo * n + hi)  # the (lo, hi) lexicographic order, hi < n
    return np.stack([key // n, key % n], axis=1)


def knn_graph(points, k=10):
    """Union-symmetrized kNN graph over points (N, 3) -> (edges (E, 2) int64 with
    edges[:, 0] < edges[:, 1], info)."""
    from sklearn.neighbors import NearestNeighbors

    pts = np.ascontiguousarray(np.asarray(points, dtype=np.float32))
    k = min(k, pts.shape[0] - 1)
    idx = NearestNeighbors(n_neighbors=k + 1).fit(pts).kneighbors(pts, return_distance=False)  # fmt: skip
    edges = _symmetric_edges(idx)
    return edges, {"knn_backend": "sklearn", "k": k, "n_edges": int(edges.shape[0])}


def knn_graphs(points, ks):
    """knn_graph for every k in ks from one query at max(ks): {k: edges}. A smaller k's neighbour list is the
    sorted list's prefix, the same set the direct query returns unless the k-th and (k + 1)-th distances tie;
    a point with such a tie sends that k to its own query, so every graph equals knn_graph(points, k)."""
    from sklearn.neighbors import NearestNeighbors

    pts = np.ascontiguousarray(np.asarray(points, dtype=np.float32))
    ks = sorted({min(k, pts.shape[0] - 1) for k in ks})
    dist, idx = NearestNeighbors(n_neighbors=ks[-1] + 1).fit(pts).kneighbors(pts)
    out = {}
    for k in ks:
        if k < ks[-1] and np.any(dist[:, k] == dist[:, k + 1]):
            out[k] = knn_graph(pts, k)[0]
        else:
            out[k] = _symmetric_edges(idx[:, : k + 1])
    return out


def whitened_pca(features, pca_variance=0.98, pca_dim=None, pca_max_dim=32):
    """Whitened projection of features (N, D) onto the leading principal axes.

    k = smallest count reaching ``pca_variance``, capped at ``pca_max_dim``
    (near-isotropic spectra would otherwise keep almost everything);
    ``pca_dim`` overrides. Returns (projection (N, k) float32, info).
    """
    from ..features import fit_feature_pca

    feats = np.asarray(features, dtype=np.float32)
    pca = fit_feature_pca(feats, n_components=None)
    evr = np.asarray(pca.explained_variance_ratio, dtype=np.float64)

    if pca_dim is not None:
        k = max(1, min(pca_dim, evr.size))
    else:
        k = int(np.searchsorted(np.cumsum(evr), pca_variance) + 1)
        k = max(1, min(k, evr.size, pca_max_dim))

    truncated = type(pca)(
        mean=pca.mean,
        components=pca.components[:k],
        explained_variance_ratio=pca.explained_variance_ratio[:k],
        singular_values=pca.singular_values[:k],
        n_samples=pca.n_samples,
    )
    proj = truncated.transform(feats, whiten=True)
    return proj, {
        "pca_dim": k,
        "pca_input_dim": int(feats.shape[1]),
        "pca_variance_kept": float(evr[:k].sum()),
    }
