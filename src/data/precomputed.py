"""The pose-invariant part of a URDF asset, in memory and on disk.

An asset is the topology and joint data of the object plus every link's rest-pose geometry in the
root-link frame, so posing is ``world(theta) @ rest_transform_inv @ x``. On disk: `<uid>.meta.json`
(topology, joint names and types, part properties) and `<uid>.geom.npz` (ragged per-link arrays as
concat + offsets, joint arrays). `src/data/urdf_asset.py` builds one from a URDF; the dataset reads
either source through the same class. Shape letters: L links, V vertices, F faces, M links with geometry.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.joints import ACTUATED

FORMAT_VERSION = 1
META_SUFFIX = ".meta.json"
GEOM_SUFFIX = ".geom.npz"
# the metadata keys the dataset reads; files written by older code carry extra ones
TOPOLOGY_KEYS = ("all_link_names", "root_link", "parent_link", "joint_name", "joint_type", "link_part_ids", "part_link_names")  # fmt: skip


def same_topology(meta_a, meta_b):
    """Whether two metadata dicts agree on TOPOLOGY_KEYS and on the part-property keys they share."""
    if any(meta_a[k] != meta_b[k] for k in TOPOLOGY_KEYS):
        return False
    for pa, pb in zip(meta_a["part_properties"], meta_b["part_properties"]):
        if any(pa[k] != pb[k] for k in set(pa) & set(pb)):
            return False
    return True


def asset_paths(obj_dir, uid):
    obj_dir = Path(obj_dir)
    return obj_dir / f"{uid}{META_SUFFIX}", obj_dir / f"{uid}{GEOM_SUFFIX}"


def is_precomputed(obj_dir, uid):
    meta, geom = asset_paths(obj_dir, uid)
    return meta.exists() and geom.exists()


@dataclass(slots=True)
class PrecomputedLink:
    """One link's rest-pose geometry."""

    link_idx: int
    link_name: str
    vertices: np.ndarray  # (V, 3) float32, rest pose, root frame
    faces: np.ndarray  # (F, 3) int32
    face_areas: np.ndarray  # (F,) float32
    face_cdf: np.ndarray  # (F,) float32, cumulative area, ends at 1
    face_normals: np.ndarray  # (F, 3) float32 unit, outward (bbox rule), rest pose
    rest_transform: np.ndarray  # (4, 4) float64, link -> root at rest
    rest_transform_inv: np.ndarray  # (4, 4) float64

    @property
    def area(self):
        return float(self.face_areas.sum())


def topological_order(parent_idx):
    """(L,) int64 link indices with every parent before its children; unreachable links last."""
    L = len(parent_idx)
    order, placed = [], set()
    while len(order) < L:
        ready = [
            i
            for i in range(L)
            if i not in placed and (parent_idx[i] < 0 or parent_idx[i] in placed)
        ]
        if not ready:  # unreachable links go last
            ready = [i for i in range(L) if i not in placed]
        order += ready
        placed.update(ready)
    return np.array(order, dtype=np.int64)


@dataclass(slots=True)
class PrecomputedAsset:
    """Everything pose-invariant about one asset.

    `meta["metadata"]` carries the topology in all_link_names order: all_link_names, root_link,
    parent_link, joint_name, joint_type (fields of the joint whose CHILD is that link; "" on the root),
    link_part_ids (each link's part-owning link: itself or its nearest ancestor across fixed joints),
    part_link_names and part_properties. Per-link arrays are in the same order; `links` holds only the
    links with geometry.
    """

    uid: str
    meta: dict
    links: list
    kinematic_distance: (
        np.ndarray
    )  # (L, L) float32 tree distance in movable joints, -1 = unconnected
    joint_origin: np.ndarray  # (L, 4, 4) float64, joint frame in the parent link frame
    joint_axis: np.ndarray  # (L, 3) float64 unit, in the joint frame
    theta_min: (
        np.ndarray
    )  # (L, 1) float32; (-pi, pi) on a continuous joint, 0 on fixed and root
    theta_max: np.ndarray  # (L, 1) float32
    joint_class: np.ndarray  # (L,) int64: fixed 0, prismatic 1, revolute 2
    # derived in __post_init__
    parent_idx: np.ndarray = field(init=False)  # (L,) int64, -1 on the root
    topo_order: np.ndarray = field(init=False)  # (L,) int64, parents before children
    actuated: np.ndarray = field(
        init=False
    )  # (A,) int64 links moved by their own joint

    def __post_init__(self):
        m = self.meta["metadata"]
        names = m["all_link_names"]
        idx = {n: i for i, n in enumerate(names)}
        self.parent_idx = np.array(
            [idx[p] if p else -1 for p in m["parent_link"]], dtype=np.int64
        )
        self.topo_order = topological_order(self.parent_idx)
        self.actuated = np.flatnonzero([t in ACTUATED for t in m["joint_type"]]).astype(
            np.int64
        )

    @property
    def n_links(self):
        return len(self.meta["metadata"]["all_link_names"])

    @property
    def joint_types(self):
        return self.meta["metadata"]["joint_type"]

    @property
    def joint_names(self):
        return self.meta["metadata"]["joint_name"]


def _concat(arrays, dtype):
    """Ragged per-link arrays -> (values (sum, ...), offsets (n + 1,))."""
    kept = [np.asarray(a, dtype=dtype) for a in arrays]
    offsets = np.zeros(len(kept) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([a.shape[0] for a in kept])
    return np.concatenate(kept, axis=0), offsets


def write_asset(obj_dir, asset):
    """Write `<uid>.meta.json` + `<uid>.geom.npz` into `obj_dir`; returns their paths."""
    meta_path, geom_path = asset_paths(obj_dir, asset.uid)
    links = asset.links
    payload = {
        "format_version": FORMAT_VERSION,
        "uid": asset.uid,
        "dataset": asset.meta.get("dataset", ""),
        "metadata": asset.meta["metadata"],
        "mesh_link_indices": [int(l.link_idx) for l in links],
        "mesh_link_names": [l.link_name for l in links],
        "counts": {
            "links": asset.n_links,
            "mesh_links": len(links),
            "vertices": int(sum(len(l.vertices) for l in links)),
            "faces": int(sum(len(l.faces) for l in links)),
        },
    }
    meta_path.write_text(json.dumps(payload, indent=1, sort_keys=True))

    verts, vert_off = _concat([l.vertices for l in links], np.float32)
    faces, face_off = _concat([l.faces for l in links], np.int32)
    np.savez_compressed(
        geom_path,
        verts=verts,
        vert_offsets=vert_off,
        faces=faces,
        face_offsets=face_off,
        face_areas=_concat([l.face_areas for l in links], np.float32)[0],
        face_cdf=_concat([l.face_cdf for l in links], np.float32)[0],
        face_normals=_concat([l.face_normals for l in links], np.float32)[0],
        rest_transform=np.stack([l.rest_transform for l in links]).astype(np.float64),
        rest_transform_inv=np.stack([l.rest_transform_inv for l in links]).astype(
            np.float64
        ),
        kinematic_distance=np.asarray(asset.kinematic_distance, dtype=np.float32),
        joint_origin=np.asarray(asset.joint_origin, dtype=np.float64),
        joint_axis=np.asarray(asset.joint_axis, dtype=np.float64),
        theta_min=np.asarray(asset.theta_min, dtype=np.float32),
        theta_max=np.asarray(asset.theta_max, dtype=np.float32),
        joint_class=np.asarray(asset.joint_class, dtype=np.int64),
    )
    return meta_path, geom_path


def load_asset(obj_dir, uid):
    """Read back a `PrecomputedAsset`; raises if absent or on a stale format version."""
    meta_path, geom_path = asset_paths(obj_dir, uid)
    if not (meta_path.exists() and geom_path.exists()):
        raise FileNotFoundError(f"no precomputed asset for {uid} in {obj_dir}")
    meta = json.loads(meta_path.read_text())
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"{meta_path}: format_version {meta.get('format_version')}, "
            f"expected {FORMAT_VERSION}"
        )
    # Each npz member is decompressed on access: read every array once.
    z = {k: v for k, v in np.load(geom_path).items()}
    vo, fo = z["vert_offsets"], z["face_offsets"]
    links = [
        PrecomputedLink(
            link_idx=int(idx),
            link_name=name,
            vertices=z["verts"][vo[i] : vo[i + 1]],
            faces=z["faces"][fo[i] : fo[i + 1]],
            face_areas=z["face_areas"][fo[i] : fo[i + 1]],
            face_cdf=z["face_cdf"][fo[i] : fo[i + 1]],
            face_normals=z["face_normals"][fo[i] : fo[i + 1]],
            rest_transform=z["rest_transform"][i],
            rest_transform_inv=z["rest_transform_inv"][i],
        )
        for i, (idx, name) in enumerate(
            zip(meta["mesh_link_indices"], meta["mesh_link_names"], strict=True)
        )
    ]
    return PrecomputedAsset(
        uid=meta["uid"],
        meta=meta,
        links=links,
        kinematic_distance=z["kinematic_distance"],
        joint_origin=z["joint_origin"],
        joint_axis=z["joint_axis"],
        theta_min=z["theta_min"],
        theta_max=z["theta_max"],
        joint_class=z["joint_class"],
    )
