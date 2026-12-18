"""The vectorized segment sums and the scatter-matrix PCA against their direct formulations."""

import numpy as np

from src.inference.clustering.base import label_centroids, segment_sum
from src.inference.clustering.mesh_refine import face_labels_by_majority
from src.inference.features import fit_feature_pca


def test_segment_sum_matches_add_at():
    rng = np.random.default_rng(0)
    values = rng.standard_normal((5000, 17)).astype(np.float32)
    labels = rng.integers(0, 9, 5000)
    labels[labels == 4] = 5  # one empty segment
    ref = np.zeros((9, 17), dtype=np.float32)
    np.add.at(ref, labels, values)
    assert np.allclose(segment_sum(values, labels, 9), ref, atol=1e-4)
    cents = label_centroids(values, labels, 9)
    counts = np.bincount(labels, minlength=9)
    assert np.allclose(cents, ref / np.maximum(counts, 1)[:, None], atol=1e-5)
    assert np.all(cents[4] == 0)


def test_face_vote_matches_add_at():
    rng = np.random.default_rng(1)
    faces = rng.integers(-1, 40, 3000)
    labels = rng.integers(0, 6, 3000)
    ref = np.zeros((40, 6), dtype=np.int64)
    valid = faces >= 0
    np.add.at(ref, (faces[valid], labels[valid]), 1)
    expected = np.where(ref.sum(1) > 0, ref.argmax(1), -1)
    assert np.array_equal(face_labels_by_majority(labels, faces, 40), expected)


def test_scatter_pca_matches_svd():
    rng = np.random.default_rng(2)
    x = (rng.standard_normal((3000, 24)) * np.linspace(3, 0.1, 24)).astype(np.float32)
    pca = fit_feature_pca(x, n_components=None)
    centered = x - x.mean(0)
    _, sv, vt = np.linalg.svd(centered.astype(np.float64), full_matrices=False)
    assert np.allclose(pca.singular_values, sv, rtol=1e-4)
    assert np.allclose(np.abs(pca.components @ vt.T), np.eye(24), atol=1e-3)
    assert np.allclose(pca.explained_variance_ratio, sv**2 / (sv**2).sum(), atol=1e-6)
    proj = pca.transform(x, whiten=True)
    ref = centered @ vt.T / (sv / np.sqrt(x.shape[0] - 1))
    assert np.allclose(np.abs(proj), np.abs(ref), atol=1e-3)


def test_spherical_kmeans_keeps_k_after_a_reseed_before_convergence(monkeypatch):
    """Two identical initial centers empty one slot on the first pass; the loop then runs to its tolerance
    exit, which must not fire on a reseeding iteration (before 2026-10-11 it could, returning K - 1 clusters)."""
    import sklearn.cluster

    from src.inference.clustering.base import _l2_normalize
    from src.inference.clustering.kmeans import _spherical_kmeans

    rng = np.random.default_rng(890)
    feats = _l2_normalize(rng.standard_normal((200, 8)).astype(np.float32))  # (N, D)

    def dup_init(x, n_clusters, random_state):
        c = x[:n_clusters].copy()
        c[1] = c[0]
        return c, None

    monkeypatch.setattr(sklearn.cluster, "kmeans_plusplus", dup_init)
    for k in (3, 4, 5):
        labels, _, _ = _spherical_kmeans(feats, k, 890, n_init=1, max_iter=50)
        assert np.unique(labels).size == k


def test_spherical_kmeans_keeps_k_when_the_last_iteration_reseeds(monkeypatch):
    """Two identical initial centers empty one slot on the first pass; with max_iter=1 that pass is the last."""
    import sklearn.cluster

    from src.inference.clustering.base import _l2_normalize
    from src.inference.clustering.kmeans import _spherical_kmeans

    rng = np.random.default_rng(0)
    feats = _l2_normalize(rng.standard_normal((200, 8)).astype(np.float32))  # (N, D)

    def dup_init(x, n_clusters, random_state):
        c = x[:n_clusters].copy()
        c[1] = c[0]
        return c, None

    monkeypatch.setattr(sklearn.cluster, "kmeans_plusplus", dup_init)
    labels, _, _ = _spherical_kmeans(feats, 4, 0, n_init=1, max_iter=1)
    assert np.unique(labels).size == 4
