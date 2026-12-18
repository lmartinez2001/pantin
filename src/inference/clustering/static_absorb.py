"""The static part absorbs what no moving part explains: noise clustering (Dave, 1991) on mesh components.

k-means gives every part one centroid. The static body is not one feature mode (frames, rails, hinges, panels), so
its off-mode pieces fall to the nearest moving part and inflate that part's box. Here each mesh component (atom)
joins the moving part whose centroid explains it within `delta` (cosine distance of the atom's mean feature), and
the static part otherwise. The static part is named by the twist field: the largest cluster it calls static.
"""

import numpy as np

from src.joints import STATIC_TWIST_FLOOR

from .base import _l2_normalize
from .mesh_refine import mesh_components


def _weighted_median(values, weights):
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return values[order][np.searchsorted(cum, 0.5 * cum[-1])]


def static_absorb_refine(
    labels,
    points=None,
    *,
    twists,
    features,
    mesh_faces,
    face_indices,
    mesh_vertices=None,
    face_components=None,
    delta=0.05,
    static_twist=STATIC_TWIST_FLOOR,
    max_iters=5,
):
    """labels (N,) -> (labels (N,), info). twists (N, 6), features (N, C), face_indices (N,) the face of each point
    (-1 = off the mesh, label kept), face_components (F,) the mesh's components when the caller holds them.

    Lloyd steps on the atoms at fixed K: the cost of atom a for part k is 1 - f_a . mu_k, capped at `delta` for the
    static part; a part left without an atom keeps its cheapest one. `points` and `mesh_vertices` are unused
    (stage signature)."""
    labels = np.asarray(labels, dtype=np.int64)
    face_indices = np.asarray(face_indices, dtype=np.int64)
    if face_components is None:
        face_components = mesh_components(mesh_faces)
    on = face_indices >= 0  # (N,)
    ids, dense = np.unique(labels[on], return_inverse=True)  # (n_on,) labels as 0..K-1
    K = ids.size
    info = {
        "moved_fraction": 0.0,
        "atoms_moved": 0,
        "n_atoms": 0,
        "n_labels_after": int(np.unique(labels).size),
    }
    if K < 2:
        return labels.copy(), info

    _, atom = np.unique(
        face_components[face_indices[on]], return_inverse=True
    )  # (n_on,) atom of each point
    order = np.argsort(atom, kind="stable")
    w = np.bincount(atom).astype(np.float64)  # (A,) points per atom
    starts = np.concatenate([[0], np.cumsum(w.astype(np.int64))[:-1]])
    f = _l2_normalize(np.asarray(features, dtype=np.float32)[on]).astype(
        np.float64
    )  # (n_on, C)
    fa = _l2_normalize(
        np.add.reduceat(f[order], starts, axis=0)
    )  # (A, C) unit mean feature of each atom
    ta = (
        np.add.reduceat(np.asarray(twists, dtype=np.float64)[on][order], starts, axis=0)
        / w[:, None]
    )  # (A, 6)
    tn = np.linalg.norm(ta, axis=1)  # (A,)
    alab = (
        np.bincount(atom * K + dense, minlength=w.size * K).reshape(-1, K).argmax(1)
    )  # (A,) majority label
    first = alab.copy()

    # the static part: the largest cluster the twist field calls static, else the stillest one
    size = np.bincount(alab, weights=w, minlength=K)
    still = np.asarray(
        [
            _weighted_median(tn[alab == k], w[alab == k]) if size[k] else np.inf
            for k in range(K)
        ]
    )
    static = np.flatnonzero(still < static_twist)
    b = int(static[np.argmax(size[static])]) if static.size else int(np.argmin(still))

    for _ in range(max_iters):  # Lloyd steps, each reading the previous labels
        sums = np.zeros((K, fa.shape[1]))
        np.add.at(sums, alab, fa * w[:, None])
        cost = 1.0 - fa @ _l2_normalize(sums).T  # (A, K)
        cost[:, np.bincount(alab, minlength=K) == 0] = np.inf
        cost[:, b] = np.minimum(cost[:, b], delta)
        new = cost.argmin(1)
        for k in np.flatnonzero(
            np.isfinite(cost[0]) & (np.bincount(new, minlength=K) == 0)
        ):
            new[np.argmin(cost[:, k])] = k  # K holds
        if np.array_equal(new, alab):
            break
        alab = new

    out = labels.copy()
    out[on] = ids[alab[atom]]
    info.update(
        moved_fraction=float(np.mean(out != labels)),
        atoms_moved=int(np.sum(alab != first)),
        n_atoms=int(w.size),
        n_labels_after=int(np.unique(out).size),
    )
    return out, info
