"""Particulate's face-level post-processing, vectorized and trimesh-free:
per-face majority vote, connected-component refinement, per-part submeshes.
Throughout: vertices (V, 3), faces (F, 3) int, face_labels (F,) int with
-1 = undefined, face_indices (N,) int with -1 = point off the mesh.
Ties break toward the smaller label; component dominance is by surface area."""

import numpy as np

from .refine import _components


def _face_areas(vertices, faces):
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return 0.5 * np.linalg.norm(cross, axis=1)


def _face_centroids(vertices, faces):
    return vertices[faces].mean(axis=1).astype(np.float32)


def _face_adjacency(faces):
    """Pairs of faces sharing an edge -> (n_pairs, 2) int64."""
    n_faces = len(faces)
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    face_of_edge = np.repeat(np.arange(n_faces, dtype=np.int64), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, face_of_edge = edges[order], face_of_edge[order]
    same = np.flatnonzero((edges[1:] == edges[:-1]).all(axis=1))
    pairs = np.stack([face_of_edge[same], face_of_edge[same + 1]], axis=1)
    return pairs[pairs[:, 0] != pairs[:, 1]]


def _nearest_defined(centroids, defined_faces, query_faces):
    """Per query face, (distance, index) of the nearest defined face centroid."""
    from scipy.spatial import cKDTree

    dist, local = cKDTree(centroids[defined_faces]).query(
        centroids[query_faces], k=1, workers=-1
    )
    return np.atleast_1d(dist), defined_faces[np.atleast_1d(local)]


def face_labels_by_majority(point_labels, face_indices, n_faces):
    """Majority vote of point_labels (N,) onto their faces -> (F,) int64, -1 = no vote."""
    face_labels = np.full(n_faces, -1, dtype=np.int64)
    face_indices = np.asarray(face_indices)
    valid = face_indices >= 0
    if not np.any(valid):
        return face_labels
    fi = face_indices[valid].astype(np.int64)
    lab = np.asarray(point_labels)[valid].astype(np.int64)
    n_labels = int(lab.max()) + 1
    counts = np.bincount(fi * n_labels + lab, minlength=n_faces * n_labels).reshape(
        n_faces, n_labels
    )
    voted = np.flatnonzero(counts.sum(axis=1) > 0)
    face_labels[voted] = counts[voted].argmax(axis=1)
    return face_labels


def mesh_components(faces):
    """Edge-connected components of a mesh's faces (F, 3) -> (F,) int64 component ids."""
    faces = np.asarray(faces, dtype=np.int64)
    return _components(len(faces), _face_adjacency(faces))[0]


def refine_face_labels_strict(vertices, faces, face_labels, comp_of_face=None):
    """Each mesh component takes its area-dominant label; fully undefined
    components adopt the nearest defined component's label -> (F,) int64.
    comp_of_face (F,): mesh_components(faces), when the caller holds it."""
    face_labels = face_labels.copy()
    areas = _face_areas(vertices, faces)
    if comp_of_face is None:
        comp_of_face = mesh_components(faces)
    # the faces of each component, ascending
    order = np.argsort(comp_of_face, kind="stable")
    components = np.split(order, np.cumsum(np.bincount(comp_of_face))[:-1])

    dominant = {}
    undefined = []
    for idx, comp in enumerate(components):
        labels = face_labels[comp]
        defined = labels >= 0
        if not np.any(defined):
            undefined.append(idx)
            continue
        uniq, inverse = np.unique(labels[defined], return_inverse=True)
        area_sums = np.bincount(inverse, weights=areas[comp[defined]])
        dominant[idx] = int(uniq[np.argmax(area_sums)])
        face_labels[comp] = dominant[idx]

    if undefined and dominant:
        centroids = _face_centroids(vertices, faces)
        defined_faces = np.concatenate([components[i] for i in dominant])
        # one tree, one query over the faces of every undefined component (a query row does not depend on
        # the others), then each component's first closest face
        query = np.concatenate([components[i] for i in undefined])  # (Q,)
        sizes = np.asarray([len(components[i]) for i in undefined])  # (U,)
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        dist, nearest = _nearest_defined(centroids, defined_faces, query)  # (Q,), (Q,)
        seg = np.repeat(np.arange(len(undefined)), sizes)  # (Q,) its component
        at_min = np.flatnonzero(dist == np.minimum.reduceat(dist, starts)[seg])
        _, first = np.unique(seg[at_min], return_index=True)
        best = nearest[at_min[first]]  # (U,) closest defined face per component
        label_of_comp = np.full(len(components), -1, dtype=np.int64)
        label_of_comp[list(dominant)] = list(dominant.values())
        face_labels[query] = np.repeat(label_of_comp[comp_of_face[best]], sizes)
    return face_labels


def refine_face_labels_nonstrict(vertices, faces, face_labels):
    """Undefined faces take the nearest defined label; then, per mesh component,
    duplicate per-label components dissolve (smallest area first) into the
    adjacent label with the largest total area -> (F,) int64."""
    face_labels = face_labels.copy()
    areas = _face_areas(vertices, faces)
    adjacency = _face_adjacency(faces)

    undefined = np.flatnonzero(face_labels == -1)
    defined = np.flatnonzero(face_labels >= 0)
    if undefined.size and defined.size:
        centroids = _face_centroids(vertices, faces)
        _, nearest = _nearest_defined(centroids, defined, undefined)
        face_labels[undefined] = face_labels[nearest]

    comp_of_face, _ = _components(len(faces), adjacency)
    for mesh_comp in np.unique(comp_of_face):
        comp_faces = np.flatnonzero(comp_of_face == mesh_comp)
        while True:
            sub_adj = adjacency[
                (comp_of_face[adjacency[:, 0]] == mesh_comp)
                & (face_labels[adjacency[:, 0]] == face_labels[adjacency[:, 1]])
            ]
            part_comp, _ = _components(len(faces), sub_adj)
            frags = []  # (area, faces, label) per label-component
            for key in np.unique(part_comp[comp_faces]):
                members = comp_faces[part_comp[comp_faces] == key]
                frags.append(
                    (float(areas[members].sum()), members, int(face_labels[members[0]]))
                )
            per_label = {}
            for area, _, label in frags:
                per_label[label] = per_label.get(label, 0.0) + area
            frags.sort(key=lambda f: f[0])
            target = next(
                (f for f in frags if sum(1 for g in frags if g[2] == f[2]) > 1),
                None,
            )
            if target is None:
                break
            _, frag_faces, _ = target
            frag_set = np.zeros(len(faces), dtype=bool)
            frag_set[frag_faces] = True
            touching = adjacency[frag_set[adjacency[:, 0]] ^ frag_set[adjacency[:, 1]]]
            neighbours = np.where(
                frag_set[touching[:, 0]], touching[:, 1], touching[:, 0]
            )
            adjacent_labels = {int(lab) for lab in face_labels[neighbours]}
            face_labels[frag_faces] = max(
                adjacent_labels, key=lambda lab: per_label.get(lab, 0.0)
            )
    return face_labels


def mesh_vote_refine(
    labels,
    points=None,
    *,
    mesh_vertices,
    mesh_faces,
    face_indices,
    strict=True,
    face_components=None,
):
    """Point labels -> face vote -> mesh refinement -> point labels; off-mesh
    points keep their label. ``points`` is unused (stage signature);
    face_components (F,) is the mesh's, when the caller holds it (strict only)."""
    labels = np.asarray(labels)
    mesh_vertices = np.asarray(mesh_vertices, dtype=np.float64)
    mesh_faces = np.asarray(mesh_faces, dtype=np.int64)
    face_indices = np.asarray(face_indices, dtype=np.int64)

    face_labels = face_labels_by_majority(labels, face_indices, len(mesh_faces))
    if strict:
        refined = refine_face_labels_strict(mesh_vertices, mesh_faces, face_labels, face_components)  # fmt: skip
    else:
        refined = refine_face_labels_nonstrict(mesh_vertices, mesh_faces, face_labels)

    out = labels.copy()
    on_face = face_indices >= 0
    out[on_face] = refined[face_indices[on_face]]
    info = {
        "moved_fraction": float(np.mean(out != labels)),
        "faces_voted": int(np.sum(face_labels >= 0)),
        "n_labels_after": int(np.unique(out).size),
    }
    return out, info
