"""Shared helpers for the corpus-to-URDF converters.

Column vectors (p' = R @ p), (4, 4) transforms, URDF Z-up in metres. Link meshes
are in their own link frame (identity <visual> origin); a joint's `origin` is the
child link frame in the parent link frame.
"""

import math
import re
from xml.etree import ElementTree as ET

import numpy as np

# Y-up (glTF / USD) -> Z-up (URDF): p_zup = RG @ p_yup, i.e. (x, y, z) -> (x, -z, y).
RG = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ]
)
_SAFE = re.compile(r"[^0-9A-Za-z_]+")


def safe_name(name):
    """A URDF-legal link/joint name."""
    return _SAFE.sub("_", str(name)).strip("_") or "unnamed"


def make_transform(rot, trans):
    """Assemble a (4, 4) transform from rot (3, 3) and trans (3,)."""
    out = np.eye(4)
    out[:3, :3] = rot
    out[:3, 3] = trans
    return out


def invert_transform(mat):
    """Inverse of a rigid (4, 4) transform. Not valid for a matrix carrying scale."""
    rot = mat[:3, :3]
    out = np.eye(4)
    out[:3, :3] = rot.T
    out[:3, 3] = -rot.T @ mat[:3, 3]
    return out


def apply_transform(mat, points):
    """Apply mat (4, 4) to points (N, 3); returns (N, 3)."""
    return points @ mat[:3, :3].T + mat[:3, 3]


def orthonormalize(mat):
    """Nearest proper rotation to mat (3, 3), which may carry scale or a mirror.

    Returns (rot (3, 3), proper bool); a mirrored input gets its last axis flipped.
    """
    u, _, vt = np.linalg.svd(mat)
    rot = u @ vt
    proper = np.linalg.det(rot) > 0
    if not proper:
        u[:, -1] *= -1.0
        rot = u @ vt
    return rot, proper


def conjugate_frame(frame, rot_global=RG, scale=1.0):
    """Re-express a frame (4, 4) under p -> s G p (G = rot_global): (G R G^T, s G t)."""
    return make_transform(
        rot_global @ frame[:3, :3] @ rot_global.T,
        scale * (rot_global @ frame[:3, 3]),
    )


def matrix_to_rpy(rot):
    """URDF fixed-axis roll-pitch-yaw of rot (3, 3), R = Rz(yaw) Ry(pitch) Rx(roll)."""
    sy = max(-1.0, min(1.0, -rot[2, 0]))
    pitch = math.asin(sy)
    if abs(sy) > 1.0 - 1e-9:  # gimbal lock: fold the roll into the yaw
        roll = 0.0
        yaw = math.atan2(-rot[0, 1], rot[1, 1])
    else:
        roll = math.atan2(rot[2, 1], rot[2, 2])
        yaw = math.atan2(rot[1, 0], rot[0, 0])
    return roll, pitch, yaw


def build_urdf(model_name, links, joints, mesh_dir="assets/meshes", mesh_ext=".ply"):
    """Serialize links + joints to a URDF ElementTree (<visual> geometry only).

    links: key -> {"name", "mesh": (verts, faces) or None} in the link frame;
    joints: {name, type, parent_key, child_key, origin (4, 4), axis (3,), lower, upper}.
    """
    robot = ET.Element("robot", {"name": model_name})
    for entry in links.values():
        link = ET.SubElement(robot, "link", {"name": entry["name"]})
        if entry.get("mesh") is None:
            continue
        visual = ET.SubElement(link, "visual")
        ET.SubElement(visual, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
        geometry = ET.SubElement(visual, "geometry")
        ET.SubElement(
            geometry, "mesh", {"filename": f"{mesh_dir}/{entry['name']}{mesh_ext}"}
        )
    for joint in joints:
        node = ET.SubElement(
            robot, "joint", {"name": joint["name"], "type": joint["type"]}
        )
        origin = joint["origin"]
        ET.SubElement(
            node,
            "origin",
            {
                "xyz": " ".join(f"{v:.9g}" for v in origin[:3, 3]),
                "rpy": " ".join(f"{v:.9g}" for v in matrix_to_rpy(origin[:3, :3])),
            },
        )
        ET.SubElement(node, "parent", {"link": links[joint["parent_key"]]["name"]})
        ET.SubElement(node, "child", {"link": links[joint["child_key"]]["name"]})
        if joint["type"] == "fixed":
            continue
        ET.SubElement(
            node, "axis", {"xyz": " ".join(f"{v:.9g}" for v in joint["axis"])}
        )
        if joint["type"] == "continuous":
            continue
        ET.SubElement(
            node,
            "limit",
            {
                "lower": f"{joint['lower']:.9g}",
                "upper": f"{joint['upper']:.9g}",
                "effort": "100",
                "velocity": "1",
            },
        )
    tree = ET.ElementTree(robot)
    ET.indent(tree, space="  ")
    return tree


def compact_mesh(verts, faces):
    """Drop vertices no face references and reindex, so a PLY round trip is identity."""
    used = np.unique(faces)
    if len(used) == len(verts):
        return verts, faces
    remap = np.full(len(verts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return verts[used], remap[faces]


def link_frame_from_joints(root_key, key, joints_by_child):
    """Frame (4, 4) of link `key` in the root frame, composed from joint origins."""
    frame = np.eye(4)
    chain = []
    cur = key
    while cur != root_key:
        joint = joints_by_child[cur]
        chain.append(joint)
        cur = joint["parent_key"]
    for joint in reversed(chain):
        frame = frame @ joint["origin"]
    return frame
