"""Group mesh components (atoms) into K parts on a proximity-constrained atom graph.

Atom affinity is the exact mean pairwise cosine: with per-point unit features,
<mean f_A, mean f_B> (means left UNNORMALIZED) equals the mean pairwise
cosine, and an incoherent atom gets a short vector, hence weak affinity.
"""

import warnings

import numpy as np

from .mesh_refine import _face_adjacency
from .refine import _components


def mesh_atoms(points, mesh_faces, face_indices, min_atom_points=8, max_atom_points=0):
    """Mesh connected components as atoms -> (atom_of_point (N,) int64 with -1 =
    off mesh or below ``min_atom_points``, list of member index arrays).
    ``max_atom_points > 0`` splits larger components by k-means on position."""
    faces = np.asarray(mesh_faces, dtype=np.int64)
    face_index = np.asarray(face_indices, dtype=np.int64)
    comp_of_face, _ = _components(len(faces), _face_adjacency(faces))
    atom_of_point = np.full(points.shape[0], -1, dtype=np.int64)
    on_face = face_index >= 0
    atom_of_point[on_face] = comp_of_face[face_index[on_face]]

    atoms = []
    for raw in np.unique(atom_of_point[atom_of_point >= 0]):
        members = np.flatnonzero(atom_of_point == raw)
        if members.size < min_atom_points:
            continue
        if max_atom_points > 0 and members.size > max_atom_points:
            from sklearn.cluster import KMeans

            n_sub = int(np.ceil(members.size / max_atom_points))
            sub = KMeans(n_clusters=n_sub, n_init=3, random_state=0).fit_predict(
                points[members]
            )
            for s in range(n_sub):
                piece = members[sub == s]
                if piece.size >= min_atom_points:
                    atoms.append(piece)
        else:
            atoms.append(members)

    out = np.full(points.shape[0], -1, dtype=np.int64)
    for idx, members in enumerate(atoms):
        out[members] = idx
    return out, atoms


def atom_adjacency(points, atoms, n_neighbors=6, sample_per_atom=96, random_state=0):
    """k-nearest-atoms graph by minimum point-to-point distance over subsampled
    atoms, symmetrized -> (adj (A, A) bool, min_dist (A, A) float64)."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(random_state)
    samples, owner = [], []
    for idx, members in enumerate(atoms):
        take = members
        if members.size > sample_per_atom:
            take = rng.choice(members, sample_per_atom, replace=False)
        samples.append(points[take])
        owner.append(np.full(take.size, idx, dtype=np.int64))
    sample_points = np.concatenate(samples).astype(np.float64)
    owner = np.concatenate(owner)

    n_atoms = len(atoms)
    tree = cKDTree(sample_points)
    k = int(min(sample_points.shape[0], max(2 * sample_per_atom, 64)))
    dists, idxs = tree.query(sample_points, k=k, workers=-1)
    min_dist = np.full((n_atoms, n_atoms), np.inf, dtype=np.float64)
    src = owner[:, None].repeat(k, axis=1)
    dst = owner[idxs]
    cross = src != dst
    np.minimum.at(min_dist, (src[cross], dst[cross]), dists[cross])
    min_dist = np.minimum(min_dist, min_dist.T)
    np.fill_diagonal(min_dist, 0.0)

    adj = np.zeros((n_atoms, n_atoms), dtype=bool)
    m = int(max(1, min(n_neighbors, n_atoms - 1)))
    for i in range(n_atoms):
        order = np.argsort(min_dist[i])
        order = order[order != i][:m]
        adj[i, order] = True
        adj[order, i] = True
    return adj, min_dist


def _atom_centroid_distance(points, atoms):
    """Pairwise atom-centroid distance over the bbox diagonal -> (A, A)."""
    cents = np.stack([points[a].mean(axis=0) for a in atoms]).astype(np.float64)
    diag = max(float(np.linalg.norm(points.max(axis=0) - points.min(axis=0))), 1e-6)
    return np.linalg.norm(cents[:, None] - cents[None, :], axis=-1) / diag


def atom_graph_refine(
    labels,
    points,
    twists=None,
    *,
    mesh_vertices=None,
    mesh_faces=None,
    face_indices=None,
    features=None,
    centroid_weight=0.0,
    twist_weight=0.0,
    method="agglomerative",
    center=False,
    linkage_method="average",
    lambda_potts=0.05,
    max_iters=8,
    knn=6,
    connectivity=True,
    min_atom_points=8,
    max_atom_points=0,
    min_cluster_frac=0.0,
    min_k=0,
    record_trace=False,
):
    """Re-cluster mesh atoms into the incoming K (labels carry only K and the
    fallback). method: "agglomerative" | "kmeans" | "spectral" | "mrf" | "wavg";
    ``connectivity`` restricts merges to the ``knn`` proximity graph.
    mesh_vertices is unused (stage signature). Returns (labels (N,) int64, info)."""
    labels = np.asarray(labels, dtype=np.int64).copy()
    points = np.asarray(points, dtype=np.float32)
    n_clusters = int(np.unique(labels).size)
    info = {
        "refine": "atom_graph",
        "linkage": linkage_method,
        "connectivity": connectivity,
        "centroid_weight": float(centroid_weight),
        "twist_weight": float(twist_weight),
        "moved_fraction": 0.0,
    }
    if min_k > 0 and n_clusters < min_k:
        info["skipped"] = f"K={n_clusters} < min_k={min_k}"
        return labels, info

    atom_of_point, atoms = mesh_atoms(
        points,
        mesh_faces,
        face_indices,
        min_atom_points=min_atom_points,
        max_atom_points=max_atom_points,
    )
    n_atoms = len(atoms)
    info["n_atoms"] = n_atoms
    if n_atoms < n_clusters:
        info["skipped"] = f"{n_atoms} atoms < K={n_clusters}"
        return labels, info

    feats = np.asarray(features, dtype=np.float32)
    feats = feats / np.maximum(
        np.linalg.norm(feats, axis=1, keepdims=True).astype(np.float32), 1e-12
    )
    atom_feat = np.stack([feats[a].mean(axis=0) for a in atoms]).astype(np.float64)
    sizes = np.array([a.size for a in atoms], dtype=np.float64)
    if center:
        # Remove the asset's shared direction (unsupervised by the within-object
        # contrast; inflates every cosine toward 1), size-weighted over points.
        atom_feat = atom_feat - np.average(atom_feat, axis=0, weights=sizes)
    dist = 1.0 - atom_feat @ atom_feat.T
    if center:
        # Dots are no longer in [-1, 1]; rescale so the extra terms keep their weight.
        span = float(np.abs(dist - dist.mean()).mean())
        dist = dist / max(span, 1e-9)
        dist = dist - dist.min()

    if centroid_weight > 0.0:
        dist = dist + centroid_weight * _atom_centroid_distance(points, atoms)

    if twist_weight > 0.0 and twists is not None:
        from ...screw import fit_screw, point_reductions
        from .field_reliability import split_screw_residuals

        omega, moment = point_reductions(twists, points)
        omega = np.asarray(omega, dtype=np.float64)
        moment = np.asarray(moment, dtype=np.float64)
        screws = np.stack(
            [fit_screw(points[a], omega[a], moment[a]) for a in atoms]
        ).astype(np.float64)
        # Symmetric cross-residual (each atom under the other's screw), median-scaled.
        res_o, res_m = split_screw_residuals(points, omega, moment, screws)
        per_atom = np.stack([(res_o[a] + res_m[a]).mean(axis=0) for a in atoms])
        cross = 0.5 * (per_atom + per_atom.T)
        scale = float(np.median(cross[cross > 0])) if (cross > 0).any() else 1.0
        dist = dist + twist_weight * (cross / max(scale, 1e-12))

    scatter_args = (
        labels,
        points,
        atoms,
        n_clusters,
        info,
        min_cluster_frac,
        record_trace,
    )

    if method == "wavg":
        # Exact size-weighted average linkage: the point-weighted mean affinity
        # between two atom sets is <M_A, M_B> with M the point-weighted mean.
        means = atom_feat.copy()
        totals = sizes.copy()
        active = list(range(n_atoms))
        member_of = {i: [i] for i in range(n_atoms)}
        adj = None
        if connectivity:
            adj, _ = atom_adjacency(points, atoms, n_neighbors=knn)

        while len(active) > n_clusters:
            idx = np.array(active)
            sub = means[idx]
            aff = sub @ sub.T
            np.fill_diagonal(aff, -np.inf)
            if adj is not None:
                allowed = adj[np.ix_(idx, idx)]
                if allowed.any():
                    aff = np.where(allowed, aff, -np.inf)
                else:  # proximity graph exhausted: finish unconstrained
                    adj = None
                    aff = sub @ sub.T
                    np.fill_diagonal(aff, -np.inf)
            i, j = np.unravel_index(int(np.argmax(aff)), aff.shape)
            a, b = int(idx[i]), int(idx[j])
            total = totals[a] + totals[b]
            means[a] = (totals[a] * means[a] + totals[b] * means[b]) / total
            totals[a] = total
            member_of[a].extend(member_of.pop(b))
            active.remove(b)
            if adj is not None:
                adj[a] |= adj[b]
                adj[:, a] |= adj[:, b]
                adj[a, a] = False

        atom_labels = np.zeros(n_atoms, dtype=np.int64)
        for lab, root in enumerate(active):
            atom_labels[np.array(member_of[root], dtype=np.int64)] = lab
        return _scatter_atom_labels(atom_labels, *scatter_args)

    if method == "spectral":
        affinity = np.exp(-dist / max(float(np.median(dist[dist > 0])), 1e-9))
        np.fill_diagonal(affinity, 1.0)
        if connectivity:
            adj, _ = atom_adjacency(points, atoms, n_neighbors=knn)
            affinity = affinity * (adj | np.eye(n_atoms, dtype=bool))
        from sklearn.cluster import SpectralClustering

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            atom_labels = SpectralClustering(
                n_clusters=n_clusters,
                affinity="precomputed",
                assign_labels="kmeans",
                random_state=0,
            ).fit_predict(affinity)
        return _scatter_atom_labels(atom_labels, *scatter_args)

    if method == "mrf":
        # Size-weighted alpha-expansion on the proximity graph, warm-started
        # from the incoming labels' per-atom majority.
        from .graph_cut import minimize_mrf

        adj, min_dist = atom_adjacency(points, atoms, n_neighbors=knn)
        pairs = np.array(list(zip(*np.where(np.triu(adj, 1)))), dtype=np.int64)
        if pairs.size == 0:
            info["skipped"] = "empty atom adjacency"
            return labels, info
        init = np.array(
            [np.bincount(labels[a], minlength=n_clusters).argmax() for a in atoms],
            dtype=np.int64,
        )
        edge_w = lambda_potts * np.sqrt(sizes[pairs[:, 0]] * sizes[pairs[:, 1]])
        current = init.copy()
        for _ in range(max_iters):
            cents = np.zeros((n_clusters, atom_feat.shape[1]), dtype=np.float64)
            for lab in range(n_clusters):
                sel = current == lab
                if sel.any():
                    cents[lab] = np.average(atom_feat[sel], axis=0, weights=sizes[sel])
            norms = np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12)
            unary = sizes[:, None] * (1.0 - atom_feat @ (cents / norms).T)
            moved, _ = minimize_mrf(
                unary, pairs, edge_w, current, max_cycles=1, random_state=0
            )
            if np.array_equal(moved, current):
                break
            current = moved
        info["atoms_moved"] = int(np.count_nonzero(current != init))
        return _scatter_atom_labels(current, *scatter_args)

    if method == "kmeans":
        blocks = [atom_feat]
        if centroid_weight > 0.0:
            cents = np.stack([points[a].mean(axis=0) for a in atoms]).astype(np.float64)
            diag = max(
                float(np.linalg.norm(points.max(axis=0) - points.min(axis=0))), 1e-6
            )
            blocks.append(centroid_weight * cents / diag)
        desc = np.concatenate(blocks, axis=1)

        from sklearn.cluster import KMeans

        atom_labels = KMeans(
            n_clusters=n_clusters, n_init=10, random_state=0
        ).fit_predict(desc, sample_weight=sizes)
        return _scatter_atom_labels(atom_labels, *scatter_args)

    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2.0

    from sklearn.cluster import AgglomerativeClustering

    kwargs = dict(n_clusters=n_clusters, metric="precomputed", linkage=linkage_method)
    if connectivity:
        adj, _ = atom_adjacency(points, atoms, n_neighbors=knn)
        info["adjacency_density"] = float(adj.mean())
        kwargs["connectivity"] = adj
    with warnings.catch_warnings():
        # sklearn warns when the atoms form more than K proximity components.
        warnings.simplefilter("ignore")
        atom_labels = AgglomerativeClustering(**kwargs).fit_predict(dist)

    return _scatter_atom_labels(atom_labels, *scatter_args)


def _scatter_atom_labels(
    atom_labels, labels, points, atoms, n_clusters, info, min_cluster_frac, record_trace
):
    """Scatter atom labels (A,) onto points; off-atom points take the nearest
    labelled point's label. A cut leaving a part below ``min_cluster_frac``
    returns the incoming labels."""
    n = labels.size
    out = np.full(n, -1, dtype=np.int64)
    for members, lab in zip(atoms, atom_labels):
        out[members] = int(lab)
    unassigned = np.flatnonzero(out < 0)
    if unassigned.size:
        from scipy.spatial import cKDTree

        assigned = np.flatnonzero(out >= 0)
        _, nearest = cKDTree(points[assigned]).query(
            points[unassigned], k=1, workers=-1
        )
        out[unassigned] = out[assigned[nearest]]

    if min_cluster_frac > 0.0:
        shares = np.bincount(out, minlength=n_clusters) / float(n)
        if shares.min() < min_cluster_frac:
            info["skipped"] = f"degenerate cut (min share {shares.min():.4f})"
            return labels, info

    info["moved_fraction"] = float(np.mean(out != labels))
    info["n_clusters_out"] = int(np.unique(out).size)
    if record_trace:
        info["trace"] = [labels.copy(), out.copy()]
    return out, info
