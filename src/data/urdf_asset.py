"""Build a `PrecomputedAsset` from a URDF directory: topology, joint arrays and the rest-pose link
geometry in the root-link frame. `scripts/py/precompute_dataset.py` writes the result to disk; the
dataset calls it live for a corpus without precomputed files. Shape letters as in precomputed.py.
"""

import logging
from collections import deque
from pathlib import Path

import numpy as np
import trimesh
from yourdfpy import URDF

from src.data.precomputed import PrecomputedAsset, PrecomputedLink, topological_order
from src.joints import ACTUATED, JOINT_PRISMATIC, JOINT_REVOLUTE

logging.getLogger("yourdfpy.urdf").setLevel(logging.ERROR)


def load_urdf(obj_dir, urdf_filename, mesh_dir, load_meshes=True):
    """yourdfpy URDF of `obj_dir`; mesh file names resolve under `obj_dir / mesh_dir`."""
    obj_dir = Path(obj_dir)
    return URDF.load(
        str(obj_dir / urdf_filename),
        build_scene_graph=load_meshes,
        load_meshes=load_meshes,
        force_mesh=True,
        filename_handler=lambda fname: str(obj_dir / mesh_dir / Path(fname).name),
    )


def joint_bounds(joint):
    """(lower, upper): the URDF limits, (-pi, pi) if continuous, (0, 0) if fixed; raises on bad limits."""
    if joint.type == "continuous":
        return -np.pi, np.pi
    if joint.type not in ACTUATED:
        return 0.0, 0.0
    limit = joint.limit
    if (
        limit is None
        or limit.lower is None
        or limit.upper is None
        or not np.isfinite([limit.lower, limit.upper]).all()
        or limit.upper <= limit.lower
    ):
        raise ValueError(f"joint {joint.name!r}: invalid limits {limit}")
    return float(limit.lower), float(limit.upper)


def _kinematic_distance(parent_idx, joint_types):
    """(L, L) int64 tree distance counting movable joints only; -1 = not connected."""
    n = len(parent_idx)
    adjacency = [[] for _ in range(n)]
    for child, parent in enumerate(parent_idx):
        if parent < 0:
            continue
        w = 0 if joint_types[child] == "fixed" else 1
        adjacency[child].append((parent, w))
        adjacency[parent].append((child, w))
    dist = np.full((n, n), -1, dtype=np.int64)
    for start in range(n):  # 0-1 BFS
        dist[start, start] = 0
        dq = deque([start])
        while dq:
            cur = dq.popleft()
            for nb, w in adjacency[cur]:
                d = dist[start, cur] + w
                if 0 <= dist[start, nb] <= d:
                    continue
                dist[start, nb] = d
                dq.appendleft(nb) if w == 0 else dq.append(nb)
    return dist


def link_metadata(urdf):
    """Topology in all_link_names order (keys documented on PrecomputedAsset) plus kinematic_distance."""
    names = [link.name for link in urdf.robot.links]
    idx = {n: i for i, n in enumerate(names)}
    parent = [""] * len(names)
    jname = [""] * len(names)
    jtype = [""] * len(names)
    for j in urdf.robot.joints:
        parent[idx[j.child]] = j.parent
        jname[idx[j.child]] = j.name
        jtype[idx[j.child]] = j.type
    root = names[parent.index("")]
    # part-owning link: climb fixed joints to the nearest link moved by its own joint (or the root)
    owner = []
    for i in range(len(names)):
        k = i
        while jtype[k] == "fixed":
            k = idx[parent[k]]
        owner.append(k)
    part_links = sorted(set(owner))
    parent_idx = [idx[p] if p else -1 for p in parent]
    part_properties = [
        {
            "part_id": i,
            "link_name": names[i],
            "sampling_part_id": owner[i],
            "sampling_part_link_name": names[owner[i]],
            "is_root": names[i] == root,
            "is_movable": jtype[i] in ACTUATED,
            "parent_link": parent[i],
            "joint_name": jname[i],
            "joint_type": jtype[i],
        }
        for i in range(len(names))
    ]
    return {
        "all_link_names": names,
        "root_link": root,
        "parent_link": parent,
        "joint_name": jname,
        "joint_type": jtype,
        "link_part_ids": owner,
        "part_link_names": [names[k] for k in part_links],
        "part_properties": part_properties,
        "kinematic_distance": _kinematic_distance(parent_idx, jtype).tolist(),
    }


def joint_arrays(urdf, names):
    """Per link (the joint whose child it is): origin (L, 4, 4), axis (L, 3) unit (+X when the URDF omits
    it; a zero axis on a movable joint raises), theta_min / theta_max (L, 1), joint_class (L,); identity / 0
    on the root."""
    idx = {n: i for i, n in enumerate(names)}
    L = len(names)
    origin = np.tile(np.eye(4), (L, 1, 1))
    axis = np.zeros((L, 3))
    tmin = np.zeros((L, 1), dtype=np.float32)
    tmax = np.zeros((L, 1), dtype=np.float32)
    jclass = np.zeros(L, dtype=np.int64)
    for j in urdf.robot.joints:
        i = idx[j.child]
        if j.origin is not None:
            origin[i] = np.asarray(j.origin, dtype=np.float64)
        a = np.asarray((1.0, 0.0, 0.0) if j.axis is None else j.axis, dtype=np.float64)
        n = np.linalg.norm(a)
        if j.type in ACTUATED and n < 1e-12:
            raise ValueError(f"joint {j.name!r}: zero axis on a {j.type} joint")
        axis[i] = a / n if n >= 1e-12 else a  # a fixed joint's axis is never used
        tmin[i, 0], tmax[i, 0] = joint_bounds(j)
        if j.type in ("revolute", "continuous"):
            jclass[i] = JOINT_REVOLUTE
        elif j.type == "prismatic":
            jclass[i] = JOINT_PRISMATIC
    return origin, axis, tmin, tmax, jclass


def oriented_face_normals(mesh):
    """(F, 3) float32 unit face normals, outward where that can be decided.

    Winding-consistent meshes keep their authored normals. Otherwise fix_normals() decides for a closed
    volume, and an open mesh points each face away from its bbox centre.
    """
    if mesh.is_winding_consistent:
        return unit_rows(mesh.face_normals)
    src = mesh.copy()
    src.fix_normals()
    is_volume = bool(src.is_volume)
    normals = np.array(src.face_normals, dtype=np.float32)
    if not is_volume:
        centers = np.asarray(src.triangles_center, dtype=np.float32)
        ref = np.asarray(src.bounds, dtype=np.float32).mean(axis=0)
        flip = (normals * (centers - ref)).sum(axis=1) < 0.0
        normals = np.where(flip[:, None], -normals, normals)
    return unit_rows(normals)


def unit_rows(v):
    """(..., 3) float32 rows normalized; degenerate rows become +Z."""
    v = np.asarray(v, dtype=np.float32)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    out = v / np.maximum(norm, 1e-12)
    out[norm[..., 0] <= 1e-12] = (0.0, 0.0, 1.0)
    return out.astype(np.float32)


def face_cdf(vertices, faces):
    """Face areas (F,) float32 and their normalized cumsum ending at 1; a zero-area mesh raises."""
    tri = vertices[faces]
    areas = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    total = float(areas.sum())
    if total <= 1e-12:
        raise ValueError(f"zero-area mesh ({len(areas)} faces)")
    cdf = np.cumsum(areas / total)
    cdf[-1] = 1.0
    return areas.astype(np.float32), cdf.astype(np.float32)


def asset_from_urdf(obj_dir, uid, urdf_filename, mesh_dir, dataset_name=""):
    """`PrecomputedAsset` of one URDF directory, geometry at the zero pose in the root frame."""
    urdf = load_urdf(obj_dir, urdf_filename, mesh_dir)
    metadata = link_metadata(urdf)
    names = metadata["all_link_names"]
    kinematic_distance = np.asarray(metadata.pop("kinematic_distance"), np.float32)
    origin, axis, tmin, tmax, jclass = joint_arrays(urdf, names)
    parent_idx = np.array(
        [names.index(p) if p else -1 for p in metadata["parent_link"]]
    )
    rest = np.tile(
        np.eye(4), (len(names), 1, 1)
    )  # (L, 4, 4) link -> root frame at the zero pose
    for i in topological_order(parent_idx):
        if parent_idx[i] >= 0:
            rest[i] = rest[parent_idx[i]] @ origin[i]

    # every visual of a link, merged, in the root frame at the zero pose
    urdf.update_cfg({n: 0.0 for n, t in zip(metadata["joint_name"], metadata["joint_type"], strict=True) if t in ACTUATED})  # fmt: skip
    scene = urdf.scene
    by_link = {n: [] for n in names}
    for node in scene.graph.nodes_geometry:
        transform, geometry = scene.graph[node]
        mesh = scene.geometry[geometry].copy()
        mesh.apply_transform(transform)
        by_link[scene.graph.transforms.parents[node]].append(mesh)
    links = []
    for i, name in enumerate(names):
        meshes = by_link[name]
        if not meshes:
            continue
        mesh = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        areas, cdf = face_cdf(vertices, faces.astype(np.int64))
        rt = rest[i]
        links.append(
            PrecomputedLink(
                link_idx=i,
                link_name=name,
                vertices=vertices,
                faces=faces,
                face_areas=areas,
                face_cdf=cdf,
                face_normals=oriented_face_normals(mesh),
                rest_transform=rt,
                rest_transform_inv=np.linalg.inv(rt),
            )
        )
    if not links:
        raise ValueError(f"{uid}: no link has geometry")
    return PrecomputedAsset(
        uid=uid,
        meta={"uid": uid, "dataset": dataset_name, "metadata": metadata},
        links=links,
        kinematic_distance=kinematic_distance,
        joint_origin=origin,
        joint_axis=axis,
        theta_min=tmin,
        theta_max=tmax,
        joint_class=jclass,
    )
