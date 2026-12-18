#!/usr/bin/env python3
"""Convert GRScenes articulated USD assets into the repo's URDF corpus layout.

One binary instance.usd per object: /Root/Instance/Group_* Xforms are links,
PhysicsRevolute/PrismaticJoint prims (body0 parent, body1 child, localPos0/localRot0
the joint frame in body0, axis X|Y|Z) are joints. Stage units (cm) scale by
metersPerUnit, a Y-up stage is conjugated by RG, revolute limits are degrees.
Output: <out>/<uid>/{model.urdf, assets/meshes/<link>.ply, grscenes_meta.json}.

usage: python3 src/data/preprocess/grscenes_to_urdf.py --src <raw> --out <corpus> --verify
"""

import argparse
import hashlib
import json
import logging
import math
import os
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Usd, UsdGeom, UsdPhysics

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.data.preprocess.urdf_export import (  # noqa: E402
    RG,
    apply_transform,
    build_urdf,
    compact_mesh,
    conjugate_frame,
    invert_transform,
    make_transform,
    orthonormalize,
    safe_name,
)

logger = logging.getLogger("grscenes")

AXIS_VECTORS = {
    "X": np.array([1.0, 0.0, 0.0]),
    "Y": np.array([0.0, 1.0, 0.0]),
    "Z": np.array([0.0, 0.0, 1.0]),
}


def gf_matrix_to_rt(matrix):
    """Split a pxr Gf.Matrix4d into column-convention (R (3, 3), t (3,)).

    pxr uses the row-vector convention (p_world = p_local * M), so the numpy
    view has its translation in the last row and its rotation transposed.
    """
    m = np.array(matrix, dtype=np.float64).reshape(4, 4)
    return m[:3, :3].T, m[3, :3]


def quat_to_matrix(quat):
    """Rotation (3, 3), column convention, of a pxr Gf.Quat*; identity if zero."""
    w = float(quat.GetReal())
    x, y, z = (float(v) for v in quat.GetImaginary())
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n == 0.0:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def triangulate(counts, indices):
    """Fan-triangulate USD faceVertexCounts / faceVertexIndices into (F, 3) int64."""
    faces = []
    offset = 0
    for count in counts:
        if count < 3:
            offset += count
            continue
        fan = indices[offset : offset + count]
        for k in range(1, count - 1):
            faces.append((fan[0], fan[k], fan[k + 1]))
        offset += count
    return np.asarray(faces, dtype=np.int64).reshape(-1, 3)


def read_mesh(prim):
    """Geometry of one UsdGeom.Mesh prim, or None when empty.

    Returns (verts (V, 3) float64 in stage space, faces (F, 3) int64).
    """
    mesh = UsdGeom.Mesh(prim)
    points = mesh.GetPointsAttr().Get()
    if not points:
        return None
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    if not counts or not indices:
        return None
    faces = triangulate(list(counts), np.asarray(indices, dtype=np.int64))
    if faces.size == 0:
        return None
    verts = np.asarray([[p[0], p[1], p[2]] for p in points], dtype=np.float64)
    rot, trans = gf_matrix_to_rt(
        UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    )
    return verts @ rot.T + trans, faces


def group_geometry(group_prim):
    """Concatenated stage-space geometry of every Mesh under ``group_prim``.

    Returns (verts (V, 3) float64, faces (F, 3) int64) or None. Walks the whole
    subtree: some layout assets nest an empty Mesh whose child holds the points.
    """
    all_verts, all_faces, base = [], [], 0
    for prim in Usd.PrimRange(group_prim):
        if prim.GetTypeName() != "Mesh":
            continue
        got = read_mesh(prim)
        if got is None:
            continue
        verts, faces = got
        all_verts.append(verts)
        all_faces.append(faces + base)
        base += len(verts)
    if not all_verts:
        return None
    return compact_mesh(np.concatenate(all_verts), np.concatenate(all_faces))


def joint_frame(joint, body_prim):
    """Stage-space frame (4, 4) of a physics joint from its body0 side, plus handedness.

    localPos0 goes through the body's full (possibly scaled) matrix; the orientation
    uses only its orthonormalized rotation.
    """
    rot_body, trans_body = (np.eye(3), np.zeros(3))
    if body_prim and body_prim.IsValid() and body_prim.IsA(UsdGeom.Xformable):
        rot_body, trans_body = gf_matrix_to_rt(
            UsdGeom.Xformable(body_prim).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
        )
    local_pos = np.asarray(
        joint.GetLocalPos0Attr().Get() or Gf.Vec3f(0, 0, 0), dtype=np.float64
    )
    local_rot = joint.GetLocalRot0Attr().Get() or Gf.Quatf(1, 0, 0, 0)
    rot_pure, proper = orthonormalize(rot_body)
    return (
        make_transform(
            rot_pure @ quat_to_matrix(local_rot), rot_body @ local_pos + trans_body
        ),
        proper,
    )


def target_prim(stage, rel):
    """First target prim of a relationship, or None."""
    targets = rel.GetTargets() if rel else []
    return stage.GetPrimAtPath(targets[0]) if targets else None


class SkipAsset(Exception):
    """Asset cannot become a valid multi-part URDF; counted, not fatal."""


def parse_asset(usd_path):
    """Read one ``instance.usd`` into links + joints in URDF (Z-up, metre) space.

    Returns {"links", "joints", "root_key", "meters_per_unit", "up_axis"} in the form
    build_urdf takes; link meshes are (verts (V, 3) float32 in the link frame,
    faces (F, 3) int64).
    """
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise SkipAsset("stage would not open")
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    up_axis = UsdGeom.GetStageUpAxis(stage)
    rot_global = RG if up_axis == UsdGeom.Tokens.y else np.eye(3)

    instance = stage.GetPrimAtPath("/Root/Instance")
    if not instance or not instance.IsValid():
        raise SkipAsset("no /Root/Instance prim")

    groups = {}
    for child in instance.GetChildren():
        name = child.GetName()
        if not name.startswith("Group"):
            continue
        groups[str(child.GetPath())] = (safe_name(name), child)
    if len(groups) < 2:
        raise SkipAsset(
            f"{len(groups)} Group_* prim(s); need >= 2 for an articulated object"
        )

    joints = []
    for prim in instance.GetChildren():
        type_name = str(prim.GetTypeName())
        if type_name not in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint"):
            continue
        joint = UsdPhysics.Joint(prim)
        parent_prim = target_prim(stage, joint.GetBody0Rel())
        child_prim = target_prim(stage, joint.GetBody1Rel())
        if parent_prim is None or child_prim is None:
            logger.debug(
                "%s: joint %s has an unresolved body, skipped", usd_path, prim.GetName()
            )
            continue
        parent_key, child_key = str(parent_prim.GetPath()), str(child_prim.GetPath())
        if parent_key not in groups or child_key not in groups:
            logger.debug(
                "%s: joint %s references a non-Group body, skipped",
                usd_path,
                prim.GetName(),
            )
            continue

        frame, proper = joint_frame(joint, parent_prim)
        if not proper:
            logger.warning(
                "%s: body of joint %s is mirrored; its axis handedness may be flipped",
                usd_path,
                prim.GetName(),
            )
        frame_z = conjugate_frame(frame, rot_global, mpu)

        if type_name == "PhysicsRevoluteJoint":
            typed = UsdPhysics.RevoluteJoint(prim)
            lower, upper = (
                typed.GetLowerLimitAttr().Get(),
                typed.GetUpperLimitAttr().Get(),
            )
            lower = math.radians(lower) if lower is not None else None
            upper = math.radians(upper) if upper is not None else None
            kind = "revolute"
        else:
            typed = UsdPhysics.PrismaticJoint(prim)
            lower, upper = (
                typed.GetLowerLimitAttr().Get(),
                typed.GetUpperLimitAttr().Get(),
            )
            lower = lower * mpu if lower is not None else None
            upper = upper * mpu if upper is not None else None
            kind = "prismatic"

        axis_token = typed.GetAxisAttr().Get() or "X"
        axis = AXIS_VECTORS.get(str(axis_token), AXIS_VECTORS["X"])

        if (
            lower is None
            or upper is None
            or not (math.isfinite(lower) and math.isfinite(upper))
            or upper <= lower
        ):
            if kind == "revolute":
                logger.debug(
                    "%s: %s has degenerate limits -> continuous",
                    usd_path,
                    prim.GetName(),
                )
                kind, lower, upper = "continuous", None, None
            else:
                logger.debug(
                    "%s: prismatic %s has degenerate limits, skipped",
                    usd_path,
                    prim.GetName(),
                )
                continue

        joints.append(
            {
                "name": safe_name(prim.GetName()),
                "type": kind,
                "parent_key": parent_key,
                "child_key": child_key,
                "frame": frame_z,
                "axis": axis,
                "lower": lower,
                "upper": upper,
            }
        )

    if not joints:
        raise SkipAsset("no revolute/prismatic constraint")

    # URDF allows one parent per link; USD does not. Keep the first.
    seen_children, unique = set(), []
    for joint in joints:
        if joint["child_key"] in seen_children:
            logger.warning(
                "%s: %s is a second constraint on %s; dropped (URDF allows one parent)",
                usd_path,
                joint["name"],
                joint["child_key"].rsplit("/", 1)[-1],
            )
            continue
        seen_children.add(joint["child_key"])
        unique.append(joint)
    joints = unique

    child_keys = {j["child_key"] for j in joints}
    roots = [p for p in groups if p not in child_keys]
    if not roots:
        raise SkipAsset("every group is a joint child (cyclic constraint graph)")
    # The rootless group with the most geometry is the base.
    geometry = {path: group_geometry(prim) for path, (_, prim) in groups.items()}
    root_path = max(
        roots, key=lambda p: 0 if geometry[p] is None else len(geometry[p][0])
    )

    for path in groups:
        if path == root_path or path in child_keys:
            continue
        joints.append(
            {
                "name": f"fixed_{groups[path][0]}",
                "type": "fixed",
                "parent_key": root_path,
                "child_key": path,
                "frame": np.eye(4),
                "axis": AXIS_VECTORS["X"],
                "lower": None,
                "upper": None,
            }
        )

    link_frames = {root_path: np.eye(4)}
    joints_by_child = {j["child_key"]: j for j in joints}
    remaining = set(groups) - {root_path}
    while remaining:
        progressed = False
        for path in sorted(remaining):
            joint = joints_by_child.get(path)
            if joint is None or joint["parent_key"] not in link_frames:
                continue
            link_frames[path] = joint["frame"]
            remaining.discard(path)
            progressed = True
            break
        if not progressed:
            raise SkipAsset(f"{len(remaining)} group(s) unreachable from the root")

    links = {}
    for path, (name, _) in groups.items():
        entry = {"name": name, "mesh": None}
        got = geometry[path]
        if got is not None:
            verts, faces = got
            verts = mpu * (verts @ rot_global.T)
            verts = apply_transform(invert_transform(link_frames[path]), verts)
            entry["mesh"] = (verts.astype(np.float32), faces)
        links[path] = entry

    n_with_mesh = sum(1 for e in links.values() if e["mesh"] is not None)
    if n_with_mesh < 2:
        raise SkipAsset(f"only {n_with_mesh} link(s) carry geometry; need >= 2")

    for joint in joints:
        parent_frame = link_frames[joint["parent_key"]]
        joint["origin"] = (
            invert_transform(parent_frame) @ link_frames[joint["child_key"]]
        )

    return {
        "links": links,
        "joints": joints,
        "root_key": root_path,
        "meters_per_unit": mpu,
        "up_axis": str(up_axis),
    }


def asset_uid(usd_path, src_root):
    """<comm|home>_<obj|lay>_<category>_<hash>; all four fields are needed to be unique."""
    rel = Path(usd_path).relative_to(src_root).parts
    delivery = (
        "home"
        if "home" in rel[0]
        else ("comm" if "commercial" in rel[0] else safe_name(rel[0]))
    )
    try:
        idx = rel.index("articulated")
        kind = {"object": "obj", "layout": "lay"}.get(
            rel[idx - 1], safe_name(rel[idx - 1])
        )
        category, digest = safe_name(rel[idx + 1]), safe_name(rel[idx + 2])
    except (ValueError, IndexError):
        kind, category = "unk", "unk"
        digest = hashlib.sha1(str(usd_path).encode()).hexdigest()[:16]
    if len(category) > 40:
        category = category[:40]
    return f"{delivery}_{kind}_{category}_{digest}"


def write_asset(asset, out_dir, uid, usd_path, src_root):
    """Write model.urdf, one binary PLY per link and grscenes_meta.json."""
    mesh_dir = out_dir / "assets" / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for entry in asset["links"].values():
        if entry["mesh"] is None:
            continue
        verts, faces = entry["mesh"]
        trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(
            mesh_dir / f"{entry['name']}.ply", file_type="ply", encoding="binary"
        )
    build_urdf(uid, asset["links"], asset["joints"]).write(
        out_dir / "model.urdf", encoding="utf-8", xml_declaration=True
    )
    (out_dir / "grscenes_meta.json").write_text(
        json.dumps(
            {
                "uid": uid,
                "source": str(Path(usd_path).relative_to(src_root)),
                "meters_per_unit": asset["meters_per_unit"],
                "up_axis": asset["up_axis"],
                "n_links": len(asset["links"]),
                "n_joints": sum(1 for j in asset["joints"] if j["type"] != "fixed"),
                "joint_types": sorted({j["type"] for j in asset["joints"]}),
            },
            indent=2,
        )
    )


def verify_asset(asset, out_dir, usd_path):
    """Compare the written URDF's rest-pose bounds and area with the USD points.

    Returns the number of movable joint origins outside the object's bounds (+10%).
    """
    from yourdfpy import URDF

    urdf = URDF.load(
        str(out_dir / "model.urdf"),
        build_scene_graph=True,
        load_meshes=True,
        force_mesh=True,
        filename_handler=lambda fname: str(
            out_dir / "assets" / "meshes" / Path(str(fname)).name
        ),
    )
    urdf.update_cfg(
        {name: 0.0 for name, j in urdf.joint_map.items() if j.type != "fixed"}
    )

    stage = Usd.Stage.Open(str(usd_path))
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    rot_global = RG if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y else np.eye(3)
    instance = stage.GetPrimAtPath("/Root/Instance")
    expected_meshes = []
    for child in instance.GetChildren():
        if not child.GetName().startswith("Group"):
            continue
        got = group_geometry(child)
        if got is not None:
            verts, faces = got
            expected_meshes.append(
                trimesh.Trimesh(mpu * (verts @ rot_global.T), faces, process=False)
            )

    scene = urdf.scene
    got_meshes = [
        trimesh.Trimesh(
            trimesh.transformations.transform_points(
                scene.geometry[scene.graph[node][1]].vertices, scene.graph[node][0]
            ),
            scene.geometry[scene.graph[node][1]].faces,
            process=False,
        )
        for node in scene.graph.nodes_geometry
    ]
    if len(got_meshes) != len(expected_meshes):
        raise AssertionError(f"{len(got_meshes)} link meshes != {len(expected_meshes)}")

    expected = np.concatenate([m.vertices for m in expected_meshes])
    got = np.concatenate([m.vertices for m in got_meshes])

    diag = float(np.linalg.norm(expected.max(0) - expected.min(0))) or 1.0
    atol = 1e-4 * diag
    for name, a, b in (
        ("min", got.min(0), expected.min(0)),
        ("max", got.max(0), expected.max(0)),
    ):
        if not np.allclose(a, b, atol=atol):
            raise AssertionError(
                f"rest-pose {name} mismatch (atol={atol:.2e}): {a} vs {b}"
            )

    area_got = sum(m.area for m in got_meshes)
    area_exp = sum(m.area for m in expected_meshes)
    if area_exp > 0 and abs(area_got - area_exp) / area_exp > 5e-3:
        raise AssertionError(f"surface area {area_got:.6g} vs {area_exp:.6g}")

    # A joint origin far outside the bounds means a frame composed in the wrong space.
    lo, hi = expected.min(0) - 0.1 * diag, expected.max(0) + 0.1 * diag
    outside = sum(
        1
        for j in asset["joints"]
        if j["type"] != "fixed"
        and not np.all(
            (link_frame_of(asset, j["child_key"])[:3, 3] >= lo)
            & (link_frame_of(asset, j["child_key"])[:3, 3] <= hi)
        )
    )
    return outside


def link_frame_of(asset, path):
    """Frame (4, 4) of a link in the root frame, from the written joint origins."""
    if path == asset["root_key"]:
        return np.eye(4)
    joint = next(j for j in asset["joints"] if j["child_key"] == path)
    return link_frame_of(asset, joint["parent_key"]) @ joint["origin"]


def main():
    """Convert every instance.usd under --src; returns 0 if any asset was written."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--src", required=True, help="root of the extracted GRScenes trees")
    ap.add_argument("--out", required=True, help="output corpus root")
    ap.add_argument("--limit", type=int, default=0, help="convert at most N assets")
    ap.add_argument("--verify", action="store_true", help="re-load and check rest pose")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )
    src = Path(os.path.expanduser(args.src)).resolve()
    out = Path(os.path.expanduser(args.out)).resolve()
    out.mkdir(parents=True, exist_ok=True)

    usd_paths = sorted(src.glob("*/models/*/articulated/*/*/instance.usd"))
    if not usd_paths:
        usd_paths = sorted(src.rglob("instance.usd"))
    if args.limit:
        usd_paths = usd_paths[: args.limit]
    logger.info("found %d articulated instance.usd under %s", len(usd_paths), src)

    n_ok = n_skip = n_fail = n_odd_joints = 0
    skips, failures = {}, []
    for i, usd_path in enumerate(usd_paths):
        uid = asset_uid(usd_path, src)
        out_dir = out / uid
        if (
            out_dir.exists()
            and not args.overwrite
            and (out_dir / "model.urdf").exists()
        ):
            n_ok += 1
            continue
        try:
            asset = parse_asset(usd_path)
            write_asset(asset, out_dir, uid, usd_path, src)
            if args.verify:
                try:
                    n_odd_joints += verify_asset(asset, out_dir, usd_path)
                except Exception:
                    # A left-over model.urdf would count as done on resume.
                    shutil.rmtree(out_dir, ignore_errors=True)
                    raise
            n_ok += 1
        except SkipAsset as exc:
            n_skip += 1
            skips[str(exc).split(";")[0]] = skips.get(str(exc).split(";")[0], 0) + 1
            logger.debug("skip %s: %s", uid, exc)
        except Exception as exc:
            n_fail += 1
            failures.append((uid, repr(exc)))
            logger.warning("FAIL %s: %s", uid, exc)
            if args.verbose:
                traceback.print_exc()
        if (i + 1) % 50 == 0:
            logger.info(
                "%d/%d  ok=%d skip=%d fail=%d",
                i + 1,
                len(usd_paths),
                n_ok,
                n_skip,
                n_fail,
            )

    logger.info("done: ok=%d skip=%d fail=%d -> %s", n_ok, n_skip, n_fail, out)
    if args.verify:
        logger.info("  %d joint origin(s) outside their object's bounds", n_odd_joints)
    for reason, count in sorted(skips.items(), key=lambda kv: -kv[1]):
        logger.info("  skipped %5d  %s", count, reason)
    for uid, err in failures[:20]:
        logger.info("  failed  %s  %s", uid, err)
    return 0 if n_ok else 1


if __name__ == "__main__":
    sys.exit(main())
