"""The absorb stage: components no moving part explains join the static part, K holds, off-mesh points keep their label."""

import numpy as np

from src.inference.clustering.static_absorb import static_absorb_refine


def test_static_part_absorbs_unexplained_components():
    rng = np.random.default_rng(0)
    C = 8
    modes = np.eye(C)[
        :3
    ]  # static body, moving part, an off-mode piece of the static body
    # 4 atoms of 50 points: 0 static, 1 moving, 2 off-mode (k-means gave it to the moving part), 3 static
    atom_mode = np.array([0, 1, 2, 0])
    atom = np.repeat(np.arange(4), 50)  # (200,)
    features = modes[atom_mode[atom]] + 0.01 * rng.standard_normal((200, C))  # (200, C)
    features[atom == 2] = (
        0.6 * modes[1] + 0.8 * modes[2] + 0.01 * rng.standard_normal((50, C))
    )
    twists = np.zeros((200, 6))  # (200, 6)
    twists[atom == 1, 0] = 1.0
    twists[atom == 2, 0] = 0.5
    labels = np.where((atom == 1) | (atom == 2), 7, 3)  # non-dense ids on purpose
    face_indices = atom.copy()  # one face per atom
    face_indices[:5] = -1  # off-mesh points
    labels[:5] = 7
    out, info = static_absorb_refine(
        labels, None, twists=twists, features=features, mesh_faces=None, face_indices=face_indices,
        face_components=np.arange(4),
    )  # fmt: skip
    assert (out[atom == 2] == 3).all()  # the off-mode piece went to the static part
    assert (
        (out[atom == 1] == 7).all()
        and (out[5:50] == 3).all()
        and (out[atom == 3] == 3).all()
    )
    assert (out[:5] == 7).all()  # off-mesh points untouched
    assert info["atoms_moved"] == 1 and info["n_labels_after"] == 2


def test_a_part_never_dies():
    C = 4
    atom = np.repeat(np.arange(3), 20)  # (60,)
    features = np.tile(
        np.eye(C)[0], (60, 1)
    )  # (60, C) every atom looks like the static body
    features[atom == 2] = np.eye(C)[0] + 0.5 * np.eye(C)[1]
    twists = np.zeros((60, 6))  # (60, 6)
    twists[atom == 2, 3] = 1.0
    labels = np.where(atom == 2, 1, 0)
    out, _ = static_absorb_refine(labels, None, twists=twists, features=features, mesh_faces=None, face_indices=atom, face_components=np.arange(3), delta=1e-6)  # fmt: skip
    assert np.unique(out).size == 2


def test_a_moving_part_is_one_connected_body():
    from src.inference.clustering.refine import largest_body_refine

    # a line of 30 points: static 0..9, moving part 10..19, static 20..26, a stray piece of the moving part 27..29
    points = np.stack([np.arange(30.0), np.zeros(30), np.zeros(30)], axis=1)  # (30, 3)
    labels = np.array([0] * 10 + [5] * 10 + [0] * 7 + [5] * 3)
    twists = np.zeros((30, 6))  # (30, 6)
    twists[labels == 5, 0] = 1.0
    edges = np.stack([np.arange(29), np.arange(1, 30)], axis=1)  # (29, 2) a chain
    out, info = largest_body_refine(labels, points, twists=twists, edges=edges)
    assert (out[27:] == 0).all() and (out[10:20] == 5).all() and (out[:10] == 0).all()
    assert info["fragments_dissolved"] == 1 and info["n_labels_after"] == 2


def test_the_default_stack_ends_at_the_row_the_readers_quote():
    from src.eval import readouts as R

    assert (
        R.parse_readouts(["kmeans"], R.DEFAULT_STACKS)[0].names[-1]
        == R.FINAL_READOUTS[0]
    )
    assert (
        R.final_readout(["kmeans", "kmeans+mesh", "kmeans+mesh+spatial"])
        == "kmeans+mesh+spatial"
    )


def test_one_static_part_makes_every_other_part_move():
    from src.inference.joints import predict_part_joints

    rng = np.random.default_rng(0)
    points = rng.standard_normal((300, 3))  # (300, 3)
    labels = np.repeat(np.arange(3), 100)
    twists = np.zeros((300, 6))  # (300, 6) [omega | v], origin-reduced
    twists[labels == 1, 5] = 1.0  # a strong slide along z
    twists[labels == 2, 3] = 0.05  # a weak slide along x: under the relative floor
    assert predict_part_joints(points, twists, labels)["types"].tolist() == [0, 1, 0]
    j = predict_part_joints(points, twists, labels, static_part=0)
    assert j["types"].tolist() == [0, 1, 1] and abs(j["axis_dir"][2, 0]) > 0.99


def test_a_weak_part_takes_the_axis_its_mount_surface_faces():
    from src.inference.joints import mount_axes

    rng = np.random.default_rng(0)
    panel = np.concatenate(
        [rng.uniform(-0.2, 0.2, (400, 2)), np.zeros((400, 1))], axis=1
    )  # (400, 3) the plane z = 0
    knob = np.concatenate(
        [rng.uniform(-0.02, 0.02, (40, 2)), rng.uniform(0, 0.03, (40, 1))], axis=1
    )  # (40, 3)
    points = np.concatenate([panel, knob])  # (440, 3)
    normals = np.concatenate(
        [np.tile([0.0, 0.0, 1.0], (400, 1)), rng.standard_normal((40, 3))]
    )  # (440, 3)
    labels = np.array([0] * 400 + [1] * 40)
    out = mount_axes(points, normals, labels, np.tile([1.0, 0.0, 0.0], (2, 1)), [1])
    assert out[1].tolist() == [0.0, 0.0, 1.0] and out[0].tolist() == [1.0, 0.0, 0.0]


def test_a_slide_travels_at_most_its_own_extent():
    from src.inference.bounds import clamp_slide_roots

    points = np.zeros((40, 3))  # (40, 3) two parts of 20 points, each 0.2 long along x
    points[:, 0] = np.tile(np.linspace(0.0, 0.2, 20), 2)
    labels = np.repeat([0, 1], 20)
    roots = np.array([[-0.1, 0.5], [-0.1, 0.5]])  # (2, 2) a travel of 0.6 each
    axis = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    out = clamp_slide_roots(
        roots, np.array([1, 2]), points, labels, axis
    )  # a slide and a hinge
    assert np.allclose(out[0], [-0.1 / 3, 0.5 / 3]) and np.allclose(out[1], roots[1])
