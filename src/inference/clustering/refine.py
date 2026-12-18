"""Spatial-coherence refiners: dissolve disconnected fragments of a cluster, or
force each geometric superpoint to one label. All take labels (N,), points
(N, 3) and return (labels (N,) int64, info with ``moved_fraction``)."""

import numpy as np

from src.joints import STATIC_TWIST_FLOOR

from ..features import l2_normalize
from .base import knn_graph


def _components(n_nodes, edges):
    """Connected components of edges (E, 2) over n_nodes -> ((n_nodes,) int64, count).

    Components are numbered by the root a union-find leaves (edges in order, parent[find(a)] = find(b)), the
    numbering the mesh and spatial stages always had: their exact ties (the largest fragment, equidistant
    faces) resolve in that order. Only the edges that merge two components move a root, and those are the
    spanning forest of weight = edge position, so scipy finds them and the union-find runs on them alone.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, minimum_spanning_tree

    if n_nodes == 0:
        return np.zeros(0, dtype=np.int64), 0
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    edges = edges[edges[:, 0] != edges[:, 1]]
    # a repeated (a, b) would add up in the matrix: keep its first position
    _, first = np.unique(edges[:, 0] * n_nodes + edges[:, 1], return_index=True)
    first = np.sort(first)
    graph = coo_matrix((first + 1.0, (edges[first, 0], edges[first, 1])), shape=(n_nodes, n_nodes))  # fmt: skip
    position = np.sort(minimum_spanning_tree(graph).tocoo().data).astype(np.int64) - 1
    merging = edges[position]  # (M, 2), M <= n_nodes - 1, in edge order

    parent = list(range(n_nodes))

    def find(x):  # path compression moves no root
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    # sequential by nature (each union reads the roots the previous ones left); M <= n_nodes - 1 steps
    for a, b in zip(merging[:, 0].tolist(), merging[:, 1].tolist()):
        parent[find(a)] = find(b)

    n_comp, comp = connected_components(
        coo_matrix((np.ones(len(merging)), (merging[:, 0], merging[:, 1])), shape=(n_nodes, n_nodes)),
        directed=False,
    )  # fmt: skip
    roots = np.flatnonzero(
        np.asarray(parent) == np.arange(n_nodes)
    )  # (n_comp,) one per component
    rank = np.empty(n_comp, dtype=np.int64)
    rank[comp[roots]] = np.arange(
        n_comp
    )  # roots are ascending: rank = order of the root
    return rank[comp], int(n_comp)


def static_part(labels, twists, static_twist=STATIC_TWIST_FLOOR):
    """The label of the static part of labels (N,) under the twist field twists (N, 6): the largest cluster whose
    median twist magnitude is under `static_twist`, else the stillest cluster."""
    magnitude = np.linalg.norm(np.asarray(twists), axis=1)  # (N,)
    ids, dense = np.unique(labels, return_inverse=True)
    order = np.argsort(dense, kind="stable")
    counts = np.bincount(dense)
    still = np.asarray(
        [np.median(m) for m in np.split(magnitude[order], np.cumsum(counts)[:-1])]
    )  # (K,)
    static = np.flatnonzero(still < static_twist)
    return int(
        ids[static[np.argmax(counts[static])]] if static.size else ids[np.argmin(still)]
    )


def largest_body_refine(
    labels, points, *, twists, k=12, static_twist=STATIC_TWIST_FLOOR, edges=None
):
    """A moving part is one connected body: every part but the static one keeps its largest connected fragment
    (kNN graph at k, or `edges` (E, 2)); its other fragments join the static part (`static_part`)."""
    labels = np.asarray(labels, dtype=np.int64)
    out = labels.copy()
    if edges is None:
        edges, _ = knn_graph(np.asarray(points, dtype=np.float32), k=k)
    edges = np.asarray(edges, dtype=np.int64)
    base = static_part(labels, twists, static_twist)
    same = labels[edges[:, 0]] == labels[edges[:, 1]]
    comp, n_comp = _components(
        labels.size, edges[same]
    )  # (N,) fragments: connected and of one label
    sizes = np.bincount(comp, minlength=n_comp)
    label_of = np.zeros(n_comp, dtype=np.int64)
    label_of[comp] = labels
    # the largest fragment of each label (ties: the first), kept; the others move
    order = np.lexsort((-sizes, label_of))
    keep = np.zeros(n_comp, dtype=bool)
    keep[
        order[np.concatenate([[True], label_of[order][1:] != label_of[order][:-1]])]
    ] = True
    moved = ~keep[comp] & (labels != base)
    out[moved] = base
    info = {
        "moved_fraction": float(moved.mean()),
        "fragments_dissolved": int((~keep & (label_of != base)).sum()),
        "n_labels_after": int(np.unique(out).size),
    }
    return out, info


def spatial_coherence_refine(
    labels, points, k=12, min_fragment_frac=0.10, max_iters=8, edges=None
):
    """Dissolve every connected fragment of a cluster holding less than
    ``min_fragment_frac`` of it into the neighbouring clusters (majority vote
    over neighbours outside the fragment). 0 = no-op; ``edges`` (E, 2) optional."""
    labels = np.asarray(labels, dtype=np.int64).copy()
    points = np.asarray(points, dtype=np.float32)
    n = labels.size
    original = labels.copy()
    info = {
        "refine": "spatial_coherence",
        "k": k,
        "min_fragment_frac": float(min_fragment_frac),
    }

    if min_fragment_frac <= 0:
        info.update(moved_fraction=0.0, fragments_dissolved=0, iters=0)
        return labels, info

    if edges is None:
        edges, graph_info = knn_graph(points, k=k)
        info["knn_backend"] = graph_info["knn_backend"]
    edges = np.asarray(edges, dtype=np.int64)

    # CSR-style neighbour lists over both edge directions, built once.
    both = np.concatenate([edges, edges[:, ::-1]], axis=0)
    order = np.argsort(both[:, 0], kind="stable")
    nbr_src = both[order, 0]
    nbr_dst = both[order, 1]
    starts = np.searchsorted(nbr_src, np.arange(n + 1))

    dissolved = 0
    iters = 0
    for iters in range(1, max_iters + 1):
        to_move = []
        for lab in np.unique(labels):
            members = np.flatnonzero(labels == lab)
            if members.size < 2:
                continue
            pos = -np.ones(n, dtype=np.int64)
            pos[members] = np.arange(members.size)
            mask = (labels[edges[:, 0]] == lab) & (labels[edges[:, 1]] == lab)
            sub = pos[edges[mask]]
            comp, n_comp = _components(members.size, sub)
            if n_comp <= 1:
                continue
            sizes = np.bincount(comp, minlength=n_comp)
            small = np.flatnonzero(sizes < max(1, min_fragment_frac * members.size))
            # The largest piece is the body even when every piece is under threshold.
            if small.size == n_comp:
                small = small[small != int(np.argmax(sizes))]
            for c in small:
                to_move.append(members[comp == c])
                dissolved += 1

        if not to_move:
            break

        moving = np.concatenate(to_move)
        is_moving = np.zeros(n, dtype=bool)
        is_moving[moving] = True
        new_labels = labels.copy()
        for i in moving:
            nb = nbr_dst[starts[i] : starts[i + 1]]
            nb = nb[~is_moving[nb]]
            if nb.size:
                votes = np.bincount(labels[nb])
                new_labels[i] = int(np.argmax(votes))
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels

    info.update(
        moved_fraction=float(np.mean(labels != original)),
        fragments_dissolved=int(dissolved),
        iters=int(iters),
        n_labels_before=int(np.unique(original).size),
        n_labels_after=int(np.unique(labels).size),
    )
    return labels, info


def geometric_superpoints(
    points, normals=None, n_superpoints=256, normal_weight=0.5, random_state=0
):
    """MiniBatch k-means patches over positions (scaled by the bbox diagonal)
    plus ``normal_weight`` * unit normals -> (ids (N,) int64, info)."""
    from sklearn.cluster import MiniBatchKMeans

    pts = np.asarray(points, dtype=np.float32)
    n = pts.shape[0]
    k = max(1, min(n_superpoints, n))

    lo, hi = pts.min(axis=0), pts.max(axis=0)
    scale = float(np.linalg.norm(hi - lo))
    feats = pts / max(scale, 1e-8)
    if normals is not None and normal_weight != 0.0:
        nrm = l2_normalize(np.asarray(normals, dtype=np.float32))
        feats = np.concatenate([feats, normal_weight * nrm], axis=1)

    km = MiniBatchKMeans(
        n_clusters=k, random_state=random_state, n_init=3, batch_size=4096
    )
    ids = km.fit_predict(feats).astype(np.int64)
    return ids, {
        "n_superpoints": int(np.unique(ids).size),
        "normal_weight": float(normal_weight),
        "used_normals": normals is not None,
    }


def superpoint_vote_refine(
    labels,
    points,
    normals=None,
    n_superpoints=256,
    normal_weight=0.5,
    min_purity=0.0,
    random_state=0,
    superpoints=None,
):
    """Each superpoint takes its plurality label; patches below ``min_purity``
    are left alone. ``superpoints`` (N,) int overrides the geometric ones."""
    labels = np.asarray(labels, dtype=np.int64)
    original = labels.copy()
    info = {"refine": "superpoint_vote", "min_purity": float(min_purity)}

    if superpoints is None:
        superpoints, sp_info = geometric_superpoints(
            points,
            normals=normals,
            n_superpoints=n_superpoints,
            normal_weight=normal_weight,
            random_state=random_state,
        )
        info.update(sp_info)
    superpoints = np.asarray(superpoints, dtype=np.int64)

    n_sp = int(superpoints.max()) + 1
    n_lab = int(labels.max()) + 1
    counts = np.bincount(superpoints * n_lab + labels, minlength=n_sp * n_lab).reshape(
        n_sp, n_lab
    )
    winner = counts.argmax(axis=1)
    totals = counts.sum(axis=1)
    purity = counts[np.arange(n_sp), winner] / np.maximum(totals, 1)

    apply = (totals > 0) & (purity >= min_purity)
    new_labels = np.where(apply[superpoints], winner[superpoints], labels)

    info.update(
        moved_fraction=float(np.mean(new_labels != original)),
        superpoints_voted=int(np.count_nonzero(apply)),
        mean_purity=float(purity[totals > 0].mean()) if (totals > 0).any() else 1.0,
        n_labels_before=int(np.unique(original).size),
        n_labels_after=int(np.unique(new_labels).size),
    )
    return new_labels, info
