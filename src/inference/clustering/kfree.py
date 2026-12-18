"""Readouts that choose the number of parts themselves (the K handed in is ignored).

Two families, on the unit features (N, D):
  K estimators (`ksil`, `kelbow`): a k-means sweep K = 1..K_MAX on a subsample picks K (best cosine silhouette, or
    the first K whose next cluster gains less than eps of mean cosine), then the standard spherical k-means runs at
    that K on every point.
  Over-segment and merge (`kagglo`, `kmotion`, `kover`): k-means at K0 clusters, then clusters merge while they
    look like one part: by the cosine of their centroids (`kagglo`), or with the twist field as well (`kmotion`:
    the still clusters are one static body, two moving clusters merge when their mean twists and centroids agree).
    `kover` keeps the over-segmentation as is.
A wrong K (`kdelta@D`): the standard k-means at K + D, K the true count handed in (the sensitivity to K).
A method name carries its parameters after "@" (":" between two): ksil@16, kelbow@0.004, kagglo@0.7,
kmotion@0.5:0.3, kover@16, kdelta@-1. The pieces the variants share on one object (sweep, over-segmentation) are computed once.
"""

import hashlib

import numpy as np

from src.joints import STATIC_TWIST_FLOOR

from .base import (
    Clusterer,
    ClusterResult,
    _l2_normalize,
    densify_labels,
    register,
    segment_sum,
)
from .kmeans import _spherical_kmeans

K_MAX = 16  # largest part count across the training corpora
SUB = 8000  # points used for the K sweep
SIL = 3000  # points used for the dense silhouette distance matrix
OVER_SUB = 20000  # points used to fit over-segmentation centroids
HDB_SUB = 10000  # points used to fit HDBSCAN before centroid assignment
STATIC_TWIST = STATIC_TWIST_FLOOR

_LAST: dict = {}


def _features_key(feats: np.ndarray, seed: int) -> tuple:
    """Collision-resistant cache key for per-object shared K-free computations."""
    stride = max(len(feats) // 256, 1)
    sample = np.ascontiguousarray(feats[::stride])
    digest = hashlib.blake2b(sample.view(np.uint8), digest_size=16).digest()
    return (feats.shape, str(feats.dtype), digest, int(seed))


def _shared(feats: np.ndarray, seed: int) -> dict:
    key = _features_key(feats, seed)
    if _LAST.get("key") != key:
        _LAST.clear()
        _LAST["key"] = key
    return _LAST


def k_sweep(feats, seed):
    """K = 1..K_MAX on a subsample of feats (N, D) unit rows: mean cosine objective (K_MAX,), silhouette (K_MAX,)
    (nan at K = 1)."""
    c = _shared(feats, seed)
    if "sweep" not in c:
        from sklearn.metrics import silhouette_score

        rng = np.random.default_rng(seed)
        f = feats[rng.choice(len(feats), min(SUB, len(feats)), replace=False)]  # (S, D)
        dist = np.clip(1.0 - f[:SIL] @ f[:SIL].T, 0.0, 2.0)  # (S', S') cosine distances
        np.fill_diagonal(dist, 0.0)
        obj, sil = [float((f @ _l2_normalize(f.sum(axis=0))).mean())], [np.nan]
        for k in range(2, K_MAX + 1):  # one small k-means per K
            labels, _, o = _spherical_kmeans(f, k, seed, n_init=2)
            obj.append(o / len(f))
            s = labels[:SIL]
            sil.append(float(silhouette_score(dist, s, metric="precomputed")) if np.unique(s).size > 1 else -1.0)  # fmt: skip
        c["sweep"] = (np.asarray(obj), np.asarray(sil))
    return c["sweep"]


def overseg(feats, k0, seed):
    """labels (N,) of spherical k-means at k0, its centroids fit on a subsample."""
    c = _shared(feats, seed)
    if ("over", k0) not in c:
        rng = np.random.default_rng(seed)
        f = feats[
            rng.choice(len(feats), min(OVER_SUB, len(feats)), replace=False)
        ]  # (S, D)
        _, centers, _ = _spherical_kmeans(f, k0, seed, n_init=2)
        c[("over", k0)] = np.argmax(feats @ centers.T, axis=1).astype(np.int64)
    return c[("over", k0)]


def merge_clusters(feats, labels, tau_f, twists=None, tau_t=None):
    """Greedy merge of the clusters of labels (N,): the most similar pair of centroids (cosine >= tau_f) first, the
    centroids updated after each merge. With twists (N, 6): the still clusters are merged into one static body
    first and kept apart, and a pair of moving clusters is eligible only if their mean twists differ by at most
    tau_t of the larger one. Returns labels (N,) dense."""
    labels, _ = densify_labels(labels)
    k = int(labels.max()) + 1
    sums = segment_sum(feats, labels, k).astype(np.float64)  # (k, D)
    counts = np.bincount(labels, minlength=k).astype(np.float64)  # (k,)
    group, alive, movable = np.arange(k), np.ones(k, bool), np.ones(k, bool)
    tw = None
    if twists is not None:
        tw = segment_sum(twists.astype(np.float64), labels, k)  # (k, 6)
        order = np.argsort(labels, kind="stable")
        norm = np.linalg.norm(twists, axis=1)[order]  # (N,)
        still = np.asarray([np.median(m) for m in np.split(norm, np.cumsum(counts.astype(int))[:-1])]) < STATIC_TWIST  # (k,)  # fmt: skip
        s = np.flatnonzero(still)
        if s.size:  # one static body
            group[s], movable[s], alive[s[1:]] = s[0], False, False
            sums[s[0]], tw[s[0]], counts[s[0]] = (
                sums[s].sum(axis=0),
                tw[s].sum(axis=0),
                counts[s].sum(),
            )
    while True:  # at most k merges of k <= K_MAX clusters
        ids = np.flatnonzero(alive & movable)
        if ids.size < 2:
            break
        cent = _l2_normalize(sums[ids])
        sim = cent @ cent.T  # (m, m)
        np.fill_diagonal(sim, -2.0)
        if tw is not None and tau_t is not None:
            xi = tw[ids] / counts[ids, None]  # (m, 6) mean twists
            n = np.linalg.norm(xi, axis=1)
            d = np.linalg.norm(xi[:, None] - xi[None], axis=-1) / np.maximum(
                np.maximum(n[:, None], n[None]), 1e-6
            )
            sim = np.where(d <= tau_t, sim, -2.0)
        a, b = np.unravel_index(int(sim.argmax()), sim.shape)
        if sim[a, b] < tau_f:
            break
        a, b = ids[a], ids[b]
        group[group == b] = a
        sums[a] += sums[b]
        counts[a] += counts[b]
        if tw is not None:
            tw[a] += tw[b]
        alive[b] = False
    return densify_labels(group[labels])[0]


class _KFree(Clusterer):
    default = ()  # the parameters of a bare name

    def fit_predict(self, features, n_clusters, *, points=None, twists=None, random_state=0, normalized=True, spec="", **_):  # fmt: skip
        args = [float(x) for x in spec.split(":") if x] or list(self.default)
        labels, info = self.labels(features, twists, random_state, args)
        labels = densify_labels(labels)[0]
        centroids = _l2_normalize(
            segment_sum(features, labels, int(labels.max()) + 1)
        )  # (K, D)
        return ClusterResult(labels=labels, centroids=centroids, info=info)


def _at_k(feats, k, seed):
    """The standard spherical k-means at k on every point (what the kmeans readout runs at K = GT), once per k."""
    c = _shared(feats, seed)
    if ("km", k) not in c:
        c[("km", k)] = _spherical_kmeans(feats, k, seed)[0]
    return c[("km", k)]


@register
class KSilhouette(_KFree):
    """ksil@KMAX: K = the best cosine silhouette of the sweep over 2..KMAX."""

    name = "ksil"

    def labels(self, feats, twists, seed, args):
        k_max = int(args[0]) if args else K_MAX
        k = 2 + int(np.argmax(k_sweep(feats, seed)[1][1:k_max]))
        return _at_k(feats, k, seed), {"k_selected": k}


@register
class KElbow(_KFree):
    """kelbow@EPS: the first K >= 2 whose next cluster adds less than EPS of mean cosine."""

    name = "kelbow"
    default = (0.005,)

    def labels(self, feats, twists, seed, args):
        gain = np.diff(
            k_sweep(feats, seed)[0]
        )  # (K_MAX - 1,) gain[i] = obj(i + 2) - obj(i + 1)
        small = np.flatnonzero(
            gain[1:] < args[0]
        )  # the gain of going from K = i + 2 to i + 3
        k = 2 + int(small[0]) if small.size else K_MAX
        return _at_k(feats, k, seed), {"k_selected": k}


@register
class KAgglo(_KFree):
    """kagglo@TAU: K0 clusters merged while two centroids have a cosine >= TAU."""

    name = "kagglo"
    default = (0.7,)

    def labels(self, feats, twists, seed, args):
        return merge_clusters(feats, overseg(feats, K_MAX, seed), args[0]), {}


@register
class KMotion(_KFree):
    """kmotion@TAUF:TAUT: K0 clusters; the still ones are one static body, moving ones merge when their centroids
    (cosine >= TAUF) and their mean twists (relative difference <= TAUT) agree."""

    name = "kmotion"
    default = (0.5, 0.3)

    def labels(self, feats, twists, seed, args):
        return merge_clusters(
            feats, overseg(feats, K_MAX, seed), args[0], twists, args[1]
        ), {}


@register
class KOver(_KFree):
    """kover@K0: the over-segmentation as is (what the refinement stack and the joint rules make of it)."""

    name = "kover"

    def labels(self, feats, twists, seed, args):
        return overseg(feats, int(args[0]) if args else K_MAX, seed), {}


@register
class KDelta(_KFree):
    """kdelta@D: the standard spherical k-means at K + D (at least 2), K the part count handed in: the readout given a
    wrong number of parts (kdelta@0 is the kmeans readout at K)."""

    name = "kdelta"

    def fit_predict(self, features, n_clusters, *, random_state=0, spec="", **_):  # fmt: skip
        k = max(int(n_clusters) + int(float(spec or 0)), 2)
        labels = densify_labels(_at_k(features, k, random_state))[0]
        centroids = _l2_normalize(
            segment_sum(features, labels, int(labels.max()) + 1)
        )  # (K', D)
        return ClusterResult(labels=labels, centroids=centroids, info={"k_used": k})


def _hdb_pca(feats, seed, whiten=False, pca_var=0.95, max_dim=16):
    """Subsample feats (N, D) -> (f_sub (S, D), proj (S, d)), cached per object."""
    c = _shared(feats, seed)
    if "hdb_sub" not in c:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(feats), min(HDB_SUB, len(feats)), replace=False)
        f = feats[idx]  # (S, D)
        centered = f - f.mean(axis=0, keepdims=True)
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        c["hdb_sub"] = (f, centered, s, vt)
    key = ("hdb_pca", whiten, pca_var, max_dim)
    if key not in c:
        f, centered, s, vt = c["hdb_sub"]
        var = s**2
        cum = np.cumsum(var) / max(float(var.sum()), 1e-12)
        d = int(np.searchsorted(cum, pca_var)) + 1
        d = max(2, min(d, max_dim, vt.shape[0]))
        proj = centered @ vt[:d].T  # (S, d)
        if whiten:
            scale = np.maximum(s[:d] / np.sqrt(max(len(f) - 1, 1)), 1e-6)
            proj = proj / scale
        c[key] = (f, np.ascontiguousarray(proj, dtype=np.float64))
    return c[key]


@register
class KHDBSCAN(_KFree):
    """khdb@MIN_FRAC:EPS:MIN_SAMP:WHITEN:LEAF: HDBSCAN on a PCA projection of a subsample of unit features,
    assigning all points (including noise) to the nearest recovered unit centroid in full feature space."""

    name = "khdb"
    default = (0.005, 0.0, 0.0, 0.0, 0.0)

    def labels(self, feats, twists, seed, args):
        import hdbscan

        min_frac = args[0] if len(args) > 0 else 0.005
        eps = args[1] if len(args) > 1 else 0.0
        min_samp = int(args[2]) if len(args) > 2 and args[2] > 0 else None
        whiten = bool(int(args[3])) if len(args) > 3 else False
        leaf = bool(int(args[4])) if len(args) > 4 else False

        f_sub, proj = _hdb_pca(feats, seed, whiten=whiten)
        min_cluster_size = max(10, int(round(min_frac * len(f_sub))))
        raw = (
            hdbscan.HDBSCAN(
                min_cluster_size=min_cluster_size,
                min_samples=min_samp,
                cluster_selection_epsilon=eps,
                cluster_selection_method="leaf" if leaf else "eom",
                core_dist_n_jobs=1,
            )
            .fit_predict(proj)
            .astype(np.int64)
        )
        valid = raw >= 0
        if not valid.any():
            return np.zeros(len(feats), dtype=np.int64), {"k_selected": 1, "noise": 1.0}
        sub_dense, _ = densify_labels(raw[valid])
        k = int(sub_dense.max()) + 1
        cents = _l2_normalize(segment_sum(f_sub[valid], sub_dense, k))  # (k, D)
        labels = np.argmax(feats @ cents.T, axis=1).astype(np.int64)
        return labels, {"k_selected": k, "noise": float((~valid).mean())}
