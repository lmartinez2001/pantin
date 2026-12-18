"""urdf_asset.oriented_face_normals: authored normals on winding-consistent meshes, outward on closed
ones, and away from the bbox centre on open shells with scrambled winding."""

import numpy as np
import trimesh

from src.data.urdf_asset import oriented_face_normals


def open_shell(seed=0):
    """Two disjoint open boxes with scrambled winding: neither winding-consistent nor a volume."""
    parts = []
    for dx in (0.0, 3.0):
        b = trimesh.creation.box(extents=(1, 1, 1))
        b.apply_translation([dx, 0, 0])
        keep = np.ones(len(b.faces), dtype=bool)
        keep[:2] = False  # remove a face -> open shell
        b.update_faces(keep)
        parts.append(b)
    m = trimesh.util.concatenate(parts)
    f = np.array(m.faces, copy=True)
    flip = np.random.default_rng(seed).random(len(f)) < 0.5
    f[flip] = f[flip][:, ::-1]
    return trimesh.Trimesh(vertices=np.array(m.vertices, copy=True), faces=f, process=False)  # fmt: skip


def test_unit_normals_of_the_right_shape():
    mesh = open_shell()
    n = oriented_face_normals(mesh)
    assert n.shape == (len(mesh.faces), 3) and n.dtype == np.float32
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-5)


def test_closed_mesh_points_outward():
    box = trimesh.creation.box(extents=(2, 1, 1))
    n = oriented_face_normals(box)
    assert ((n * box.triangles_center).sum(axis=1) > 0).all()


def test_winding_consistent_meshes_keep_their_normals():
    box = trimesh.creation.box(extents=(1, 1, 1))
    assert np.allclose(oriented_face_normals(box), box.face_normals, atol=1e-6)


def test_open_shell_points_away_from_the_bbox_centre():
    mesh = open_shell()
    n = oriented_face_normals(mesh)
    ref = mesh.bounds.mean(axis=0)
    assert ((n * (mesh.triangles_center - ref)).sum(axis=1) >= 0).all()
