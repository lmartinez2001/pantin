"""Field-reliability refiners: per part, trust whichever screw field is clean.

Each part L with fitted screw (omega_L, v_L) gets per-field residual variances
sigma2_omega[L], sigma2_moment[L] (shrunk toward the global mean), and the
cost is the precision-weighted residual

    cost(p, L) = ||omega_p - omega_L||^2 / sigma2_omega[L]
               + ||m_L(x_p) - m_p(x_p)||^2 / sigma2_moment[L]

alpha[L] = sigma2_moment / (sigma2_omega + sigma2_moment) is the resultant's
share. IRLS-shaped (weights refit each sweep), so no monotonicity is asserted.
Labels are never created and never emptied; all are no-ops without twists.
"""

import numpy as np

from ...screw import fit_screw, point_reductions
from ..features import TWIST_ANGULAR, TWIST_LINEAR
from .base import knn_graph
from .mesh_refine import _face_adjacency
from .refine import _components


def split_screw_residuals(points, omega, moment, models):
    """src.screw.screw_residuals with the two faces kept apart -> (res_ang (N, K), res_lin (N, K)) float64."""
    models = np.asarray(models, dtype=np.float32)
    n, k = points.shape[0], models.shape[0]
    res_ang = np.empty((n, k), dtype=np.float64)
    res_lin = np.empty((n, k), dtype=np.float64)
    for j, model in enumerate(models):
        d_ang = omega - model[TWIST_ANGULAR]
        d_lin = model[TWIST_LINEAR] + np.cross(model[TWIST_ANGULAR], points) - moment
        res_ang[:, j] = np.einsum("ij,ij->i", d_ang, d_ang)
        res_lin[:, j] = np.einsum("ij,ij->i", d_lin, d_lin)
    return res_ang, res_lin


def part_field_stats(points, omega, moment, labels, n_clusters, shrink=20.0):
    """Per-part screw models and per-field residual variances, shrunk toward the
    global mean with pseudo-count ``shrink`` and floored at 1e-12. Empty parts
    get a zero model and the global variance.
    Returns (models (K, 6) float32, sigma2_omega (K,), sigma2_moment (K,), alpha (K,))."""
    models = np.zeros((n_clusters, 6), dtype=np.float32)
    raw_o = np.zeros(n_clusters, dtype=np.float64)
    raw_m = np.zeros(n_clusters, dtype=np.float64)
    counts = np.zeros(n_clusters, dtype=np.int64)
    for lab in range(n_clusters):
        mask = labels == lab
        counts[lab] = int(mask.sum())
        if counts[lab] == 0:
            continue
        models[lab] = fit_screw(points[mask], omega[mask], moment[mask])
        d_ang = omega[mask] - models[lab][TWIST_ANGULAR]
        d_lin = (
            models[lab][TWIST_LINEAR]
            + np.cross(models[lab][TWIST_ANGULAR], points[mask])
            - moment[mask]
        )
        raw_o[lab] = float(np.einsum("ij,ij->i", d_ang, d_ang).mean())
        raw_m[lab] = float(np.einsum("ij,ij->i", d_lin, d_lin).mean())

    present = counts > 0
    global_o = float(raw_o[present].mean()) if present.any() else 1.0
    global_m = float(raw_m[present].mean()) if present.any() else 1.0
    sigma2_o = (counts * raw_o + shrink * global_o) / np.maximum(counts + shrink, 1.0)
    sigma2_m = (counts * raw_m + shrink * global_m) / np.maximum(counts + shrink, 1.0)
    sigma2_o = np.maximum(sigma2_o, 1e-12)
    sigma2_m = np.maximum(sigma2_m, 1e-12)
    alpha = sigma2_m / (sigma2_o + sigma2_m)
    return models, sigma2_o, sigma2_m, alpha


def _mesh_atoms(n, mesh_faces, face_indices, min_atom_points):
    """Mesh connected components as point index arrays, dropping small ones."""
    mesh_faces = np.asarray(mesh_faces, dtype=np.int64)
    face_indices = np.asarray(face_indices, dtype=np.int64)
    comp_of_face, n_comp = _components(len(mesh_faces), _face_adjacency(mesh_faces))
    on_face = face_indices >= 0
    comp_of_point = np.full(n, -1, dtype=np.int64)
    comp_of_point[on_face] = comp_of_face[face_indices[on_face]]
    atoms = [np.flatnonzero(comp_of_point == c) for c in range(n_comp)]
    return [a for a in atoms if a.size >= min_atom_points]


def field_reliability_refine(
    labels,
    points,
    twists=None,
    *,
    k=10,
    lambda_potts=0.2,
    max_iters=10,
    move_margin=0.25,
    min_own_cost=2.5,
    shrink=20.0,
    edges=None,
    record_trace=False,
):
    """Boundary-restricted ICM on the reliability-weighted cost: a point may only
    join a label present among its neighbours, moves only if its own cost
    exceeds ``min_own_cost`` and the best alternative clears ``move_margin``.
    Keep lambda_potts well under 2/k (an inlier's cost is ~2 by construction)."""
    labels = np.asarray(labels, dtype=np.int64).copy()
    points = np.asarray(points, dtype=np.float32)
    n = labels.size
    info = {
        "refine": "field_reliability",
        "k": k,
        "lambda_potts": float(lambda_potts),
        "min_own_cost": float(min_own_cost),
        "move_margin": float(move_margin),
        "iters": 0,
        "moved_fraction": 0.0,
    }
    if twists is None:
        info["skipped"] = "no twists"
        return labels, info

    omega, moment = point_reductions(twists, points)
    omega = np.asarray(omega, dtype=np.float64)
    moment = np.asarray(moment, dtype=np.float64)

    if edges is None:
        edges, graph_info = knn_graph(points, k=k)
        info["knn_backend"] = graph_info["knn_backend"]
    edges = np.asarray(edges, dtype=np.int64)

    both = np.concatenate([edges, edges[:, ::-1]], axis=0)
    order = np.argsort(both[:, 0], kind="stable")
    nbr_src, nbr_dst = both[order, 0], both[order, 1]
    starts = np.searchsorted(nbr_src, np.arange(n + 1))

    uniq, dense = np.unique(labels, return_inverse=True)
    n_clusters = uniq.size
    original = dense.copy()

    trace = [dense.copy()] if record_trace else None
    moved_per_iter = []
    for it in range(1, max_iters + 1):
        models, sig_o, sig_m, alpha = part_field_stats(
            points, omega, moment, dense, n_clusters, shrink=shrink
        )
        res_o, res_m = split_screw_residuals(points, omega, moment, models)
        cost = res_o / sig_o[None, :] + res_m / sig_m[None, :]

        neighbour_diff = dense[nbr_src] != dense[nbr_dst]
        disagree = np.bincount(nbr_src, neighbour_diff, n)
        boundary = np.flatnonzero(disagree > 0)
        if it == 1:
            info["n_boundary"] = int(boundary.size)

        counts = np.bincount(dense, minlength=n_clusters)
        moved = 0
        for p in boundary:
            current = dense[p]
            if counts[current] <= 1:
                continue
            if cost[p, current] < min_own_cost:
                continue
            nbrs = nbr_dst[starts[p] : starts[p + 1]]
            nbr_labels = np.unique(dense[nbrs])
            best_lab, best_cost = current, None
            for lab in nbr_labels:
                potts = lambda_potts * float(np.count_nonzero(dense[nbrs] != lab))
                total = cost[p, lab] + potts
                if best_cost is None or total < best_cost:
                    best_cost, best_lab = total, lab
            own_potts = lambda_potts * float(np.count_nonzero(dense[nbrs] != current))
            own_cost = cost[p, current] + own_potts
            if best_lab != current and best_cost < own_cost * (1.0 - move_margin):
                dense[p] = best_lab
                counts[current] -= 1
                counts[best_lab] += 1
                moved += 1

        moved_per_iter.append(int(moved))
        if record_trace:
            trace.append(dense.copy())
        if moved == 0:
            break

    info["iters"] = len(moved_per_iter)
    info["moved_per_iter"] = moved_per_iter
    info["moved_fraction"] = float(np.count_nonzero(dense != original)) / float(n)
    info["alpha"] = [round(float(a), 4) for a in alpha]
    info["mean_alpha"] = float(alpha.mean())
    info["sigma2_omega"] = [float(s) for s in sig_o]
    info["sigma2_moment"] = [float(s) for s in sig_m]
    if record_trace:
        info["trace"] = trace
    return uniq[dense], info


def mesh_region_relabel(
    labels,
    points,
    twists=None,
    *,
    mesh_vertices,
    mesh_faces,
    face_indices,
    purity=0.9,
    min_own_cost=1.5,
    move_margin=0.25,
    z_min=4.0,
    max_iters=5,
    min_atom_points=20,
    record_trace=False,
):
    """Move whole mesh components between parts by field reliability. Only
    atoms with >= ``purity`` of their points on one label move, and a move must
    clear ``min_own_cost``, ``move_margin`` and a paired z-statistic ``z_min``.
    mesh_vertices is unused (stage signature)."""
    labels = np.asarray(labels, dtype=np.int64).copy()
    points = np.asarray(points, dtype=np.float32)
    n = labels.size
    info = {
        "refine": "mesh_region_relabel",
        "purity": float(purity),
        "min_own_cost": float(min_own_cost),
        "move_margin": float(move_margin),
        "z_min": float(z_min),
        "iters": 0,
        "moved_fraction": 0.0,
        "atoms_moved": 0,
    }
    if twists is None:
        info["skipped"] = "no twists"
        return labels, info

    atoms = _mesh_atoms(n, mesh_faces, face_indices, min_atom_points)
    info["n_atoms"] = len(atoms)

    omega, moment = point_reductions(twists, points)
    omega = np.asarray(omega, dtype=np.float64)
    moment = np.asarray(moment, dtype=np.float64)

    uniq, dense = np.unique(labels, return_inverse=True)
    n_clusters = uniq.size
    original = dense.copy()
    trace = [dense.copy()] if record_trace else None

    atom_moves = []
    for it in range(1, max_iters + 1):
        models, sig_o, sig_m, alpha = part_field_stats(
            points, omega, moment, dense, n_clusters
        )
        res_o, res_m = split_screw_residuals(points, omega, moment, models)
        cost = res_o / sig_o[None, :] + res_m / sig_m[None, :]
        counts = np.bincount(dense, minlength=n_clusters)

        moved_atoms = 0
        for atom in atoms:
            atom_labels = dense[atom]
            lab_counts = np.bincount(atom_labels, minlength=n_clusters)
            current = int(np.argmax(lab_counts))
            if lab_counts[current] < purity * atom.size:
                continue
            members = atom[atom_labels == current]
            if counts[current] - members.size < 1:
                continue
            own = cost[members, current]
            own_mean = float(own.mean())
            if own_mean < min_own_cost:
                continue
            cand_means = cost[members].mean(axis=0)
            cand_means[current] = np.inf
            best = int(np.argmin(cand_means))
            best_mean = float(cand_means[best])
            if best_mean >= own_mean * (1.0 - move_margin):
                continue
            diff = own - cost[members, best]
            sem = float(diff.std(ddof=1)) / max(np.sqrt(diff.size), 1.0)
            z = float(diff.mean()) / max(sem, 1e-12)
            if z < z_min:
                continue
            dense[atom] = best
            counts = np.bincount(dense, minlength=n_clusters)
            moved_atoms += 1
            atom_moves.append(
                {
                    "iter": it,
                    "atom_points": int(atom.size),
                    "from": int(uniq[current]),
                    "to": int(uniq[best]),
                    "own_mean": round(own_mean, 3),
                    "best_mean": round(best_mean, 3),
                    "z": round(z, 2),
                }
            )

        info["iters"] = it
        if record_trace:
            trace.append(dense.copy())
        if moved_atoms == 0:
            break

    info["atoms_moved"] = len(atom_moves)
    info["atom_moves"] = atom_moves
    info["moved_fraction"] = float(np.count_nonzero(dense != original)) / float(n)
    info["mean_alpha"] = float(alpha.mean())
    if record_trace:
        info["trace"] = trace
    return uniq[dense], info


def atom_cluster_refine(
    labels,
    points,
    twists=None,
    *,
    mesh_vertices,
    mesh_faces,
    face_indices,
    features=None,
    feature_weight=1.0,
    centroid_weight=0.5,
    screw_weight=0.0,
    linkage_method="ward",
    min_cluster_frac=0.02,
    min_atom_points=8,
    min_k=4,
    record_trace=False,
):
    """Re-cluster mesh atoms into the incoming K by linkage over

        d(i,j) = feature_weight * (1 - <f_i, f_j>)
               + centroid_weight * ||c_i - c_j|| / bbox_diag
               + screw_weight   * per-field-normalized screw distance

    (ward uses the equivalent Euclidean embedding). Skipped below ``min_k``
    or when the cut leaves a part under ``min_cluster_frac`` of the points.
    mesh_vertices is unused (stage signature)."""
    labels = np.asarray(labels, dtype=np.int64).copy()
    points = np.asarray(points, dtype=np.float32)
    n = labels.size
    n_clusters = int(np.unique(labels).size)
    info = {
        "refine": "atom_cluster",
        "feature_weight": float(feature_weight),
        "centroid_weight": float(centroid_weight),
        "screw_weight": float(screw_weight),
        "moved_fraction": 0.0,
    }
    if min_k > 0 and n_clusters < min_k:
        info["skipped"] = f"K={n_clusters} < min_k={min_k}"
        return labels, info

    atoms = _mesh_atoms(n, mesh_faces, face_indices, min_atom_points)
    info["n_atoms"] = len(atoms)
    if len(atoms) < n_clusters:
        info["skipped"] = f"{len(atoms)} atoms < K={n_clusters}"
        return labels, info

    feats = np.asarray(features, dtype=np.float64)
    feats = feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)

    atom_feat = np.stack([feats[a].mean(axis=0) for a in atoms])
    atom_feat /= np.maximum(np.linalg.norm(atom_feat, axis=1, keepdims=True), 1e-12)
    atom_cent = np.stack([points[a].mean(axis=0) for a in atoms])
    diag = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    diag = max(diag, 1e-6)

    from scipy.cluster.hierarchy import fcluster, linkage

    if linkage_method == "ward":
        # For unit features ||f_i - f_j||^2 = 2 (1 - cos), so scaling each block
        # by sqrt(weight) gives d^2 = 2*wf*(1-cos) + wc*||dc||^2/diag^2.
        embed = np.concatenate(
            [
                np.sqrt(max(feature_weight, 1e-12)) * atom_feat,
                np.sqrt(max(centroid_weight, 1e-12)) * atom_cent / diag,
            ],
            axis=1,
        )
        link = linkage(embed, method="ward")
    else:
        from scipy.spatial.distance import squareform

        dist = feature_weight * (1.0 - atom_feat @ atom_feat.T)
        dist += centroid_weight * (
            np.linalg.norm(atom_cent[:, None] - atom_cent[None, :], axis=-1) / diag
        )
        if screw_weight > 0.0 and twists is not None:
            omega, moment = point_reductions(twists, points)
            omega = np.asarray(omega, dtype=np.float64)
            moment = np.asarray(moment, dtype=np.float64)
            atom_screws = np.stack(
                [fit_screw(points[a], omega[a], moment[a]) for a in atoms]
            ).astype(np.float64)
            d_o = np.linalg.norm(
                atom_screws[:, None, :3] - atom_screws[None, :, :3], axis=-1
            )
            d_v = np.linalg.norm(
                atom_screws[:, None, 3:] - atom_screws[None, :, 3:], axis=-1
            )
            scale_o = (
                max(float(np.median(d_o[d_o > 0])), 1e-6) if (d_o > 0).any() else 1.0
            )
            scale_v = (
                max(float(np.median(d_v[d_v > 0])), 1e-6) if (d_v > 0).any() else 1.0
            )
            dist += screw_weight * 0.5 * (d_o / scale_o + d_v / scale_v)
        np.fill_diagonal(dist, 0.0)
        dist = (dist + dist.T) / 2.0
        link = linkage(squareform(dist, checks=False), method=linkage_method)

    atom_labels = fcluster(link, t=n_clusters, criterion="maxclust") - 1
    if int(np.unique(atom_labels).size) < n_clusters:
        info["skipped"] = "linkage returned fewer clusters than K"
        return labels, info

    atom_sizes = np.array([a.size for a in atoms], dtype=np.int64)
    cluster_pts = np.zeros(n_clusters, dtype=np.int64)
    for lab, size in zip(atom_labels, atom_sizes):
        cluster_pts[lab] += size
    smallest = float(cluster_pts.min()) / float(max(cluster_pts.sum(), 1))
    info["min_cluster_share"] = smallest
    if smallest < min_cluster_frac:
        info["skipped"] = f"degenerate cut (min share {smallest:.4f})"
        return labels, info

    out = np.full(n, -1, dtype=np.int64)
    for atom, lab in zip(atoms, atom_labels):
        out[atom] = lab
    unassigned = np.flatnonzero(out < 0)
    if unassigned.size:
        from scipy.spatial import cKDTree

        assigned = np.flatnonzero(out >= 0)
        _, nearest = cKDTree(points[assigned]).query(
            points[unassigned], k=1, workers=-1
        )
        out[unassigned] = out[assigned[nearest]]

    info["moved_fraction"] = float(np.mean(out != labels))
    info["n_clusters_out"] = int(np.unique(out).size)
    if record_trace:
        info["trace"] = [labels.copy(), out.copy()]
    return out, info
