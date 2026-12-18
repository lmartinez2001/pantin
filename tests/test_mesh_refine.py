"""src/inference/clustering/mesh_refine: face voting, connected-component
refinement and part subdivision, on hand-built meshes where every label is
derivable by hand (two disconnected squares; a strip of four faces).
"""

import numpy as np

from src.inference.clustering.mesh_refine import (
    _face_adjacency,
    face_labels_by_majority,
    mesh_components,
    mesh_vote_refine,
    refine_face_labels_nonstrict,
    refine_face_labels_strict,
)
from src.inference.clustering.refine import _components


def two_squares():
    """Two disconnected unit squares offset in x: vertices (8, 3), faces (4, 3)."""
    v = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
        dtype=np.float64,
    )
    vertices = np.concatenate([v, v + [3.0, 0, 0]], axis=0)
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int64)
    return vertices, faces


def strip():
    """Four coplanar triangles edge-adjacent in a chain: vertices (6, 3), faces (4, 3)."""
    vertices = np.array(
        [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0]],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 3], [1, 4, 3], [1, 2, 4], [2, 5, 4]], dtype=np.int64)
    return vertices, faces


def test_face_adjacency_squares():
    _, faces = two_squares()
    adj = {tuple(sorted(p)) for p in _face_adjacency(faces)}
    assert adj == {(0, 1), (2, 3)}


def test_face_adjacency_strip_chain():
    _, faces = strip()
    adj = {tuple(sorted(p)) for p in _face_adjacency(faces)}
    assert adj == {(0, 1), (1, 2), (2, 3)}


def test_majority_vote_per_face():
    """Each face takes its majority point label; unvoted faces get -1; face -1 points are ignored."""
    labels = np.array([2, 2, 5, 5, 7])
    face_indices = np.array([0, 0, 0, 1, -1])
    out = face_labels_by_majority(labels, face_indices, n_faces=3)
    assert out.tolist() == [2, 5, -1]


def test_majority_vote_tie_breaks_low():
    """A tie goes to the smaller label (bincount/argmax convention)."""
    out = face_labels_by_majority(np.array([3, 1]), np.array([0, 0]), n_faces=1)
    assert out.tolist() == [1]


def test_strict_dominant_by_area():
    """Strict mode gives a component the label with the largest face area."""
    # All faces have area 0.5, so one -1 vote makes label 1 dominant.
    vertices, faces = strip()
    out = refine_face_labels_strict(
        vertices, faces, np.array([0, -1, 1, 1], dtype=np.int64)
    )
    assert out.tolist() == [1, 1, 1, 1]


def test_strict_undefined_component_adopts_nearest():
    """An unvoted component adopts the label of the nearest labelled one."""
    vertices, faces = two_squares()
    out = refine_face_labels_strict(
        vertices, faces, np.array([4, 4, -1, -1], dtype=np.int64)
    )
    assert out.tolist() == [4, 4, 4, 4]


def test_strict_components_stay_independent():
    vertices, faces = two_squares()
    out = refine_face_labels_strict(
        vertices, faces, np.array([0, 0, 1, 1], dtype=np.int64)
    )
    assert out.tolist() == [0, 0, 1, 1]


def test_nonstrict_fills_undefined():
    vertices, faces = strip()
    out = refine_face_labels_nonstrict(
        vertices, faces, np.array([0, -1, -1, 1], dtype=np.int64)
    )
    assert out[0] == 0 and out[3] == 1
    assert np.all(out >= 0)


def test_nonstrict_dissolves_split_label():
    """A label split into two disconnected components loses the smaller one."""
    vertices, faces = strip()
    out = refine_face_labels_nonstrict(
        vertices, faces, np.array([0, 1, 1, 0], dtype=np.int64)
    )
    for label in np.unique(out):
        member_faces = np.flatnonzero(out == label)
        adj = _face_adjacency(faces)
        same = adj[np.isin(adj[:, 0], member_faces) & np.isin(adj[:, 1], member_faces)]
        # Connected: |edges| >= |faces| - 1 within a label's face set.
        assert len(same) >= len(member_faces) - 1


def test_mesh_vote_refine_roundtrip():
    """Point labels -> face votes -> strict refinement -> point labels fixes a straggler."""
    vertices, faces = two_squares()
    labels = np.array([0] * 10 + [0] + [1] * 9)
    face_indices = np.array([0, 1] * 5 + [2] + [2, 3] * 4 + [3])
    out, info = mesh_vote_refine(
        labels,
        mesh_vertices=vertices,
        mesh_faces=faces,
        face_indices=face_indices,
        strict=True,
    )
    assert out.tolist() == [0] * 10 + [1] * 10
    assert np.isclose(info["moved_fraction"], 1 / 20)
    assert info["n_labels_after"] == 2
    cached, _ = mesh_vote_refine(
        labels,
        mesh_vertices=vertices,
        mesh_faces=faces,
        face_indices=face_indices,
        face_components=mesh_components(faces),
    )
    assert np.array_equal(cached, out)


def _union_find_components(n_nodes, edges):
    """The reference numbering: a union-find over the edges in order, components ranked by root id."""
    parent = np.arange(n_nodes)

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(n_nodes)], dtype=np.int64)
    _, dense = np.unique(roots, return_inverse=True)
    return dense, int(dense.max()) + 1 if n_nodes else 0


def test_components_number_like_the_union_find():
    """Exact ties downstream resolve by component order, so the numbering is part of the contract."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(0, 300))
        edges = rng.integers(0, max(n, 1), (int(rng.integers(0, 3 * n + 1)), 2))
        got, count = _components(n, edges)
        want, want_count = _union_find_components(n, edges)
        assert np.array_equal(got, want) and count == want_count
