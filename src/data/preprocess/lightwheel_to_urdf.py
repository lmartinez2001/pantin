#!/usr/bin/env python3
"""Convert the Lightwheel benchmark assets into the repo's URDF corpus layout.

One USD per object: /root/<Body> Xforms with PhysicsRigidBodyAPI are links, their
geometry under <Body>/Visuals; a joint prim is a direct child of the body it drives
(body1), and the root is the body whose FixedJoint has an empty body0. Stages are
Z-up metres (assumed); revolute limits are degrees.
Output: <out>/<uid>/{model.urdf, assets/meshes/<link>.ply, lightwheel_meta.json}.

usage: python3 src/data/preprocess/lightwheel_to_urdf.py --src <raw> --out <corpus> --verify
"""

import argparse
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
    apply_transform,
    build_urdf,
    compact_mesh,
    invert_transform,
    make_transform,
    orthonormalize,
    safe_name,
)

logger = logging.getLogger("lightwheel")

AXIS_VECTORS = {
    "X": np.array([1.0, 0.0, 0.0]),
    "Y": np.array([0.0, 1.0, 0.0]),
    "Z": np.array([0.0, 0.0, 1.0]),
}
JOINT_TYPES = {"PhysicsRevoluteJoint": "revolute", "PhysicsPrismaticJoint": "prismatic"}
# A revolute range wider than this is treated as unbounded rather than a limit.
MAX_REVOLUTE_DEG = 360.0


class SkipAsset(Exception):
    """Asset cannot become a valid multi-part URDF; counted, not fatal."""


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


def world_rt(prim):
    """Column-convention (R (3, 3), t (3,)) of prim's local-to-world, or identity."""
    if prim and prim.IsValid() and prim.IsA(UsdGeom.Xformable):
        return gf_matrix_to_rt(
            UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        )
    return np.eye(3), np.zeros(3)


def triangulate(counts, indices):
    """Fan-triangulate USD faceVertexCounts / faceVertexIndices into (F, 3) int64."""
    faces, offset = [], 0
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
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    if not points or not counts or not indices:
        return None
    faces = triangulate(list(counts), np.asarray(indices, dtype=np.int64))
    if faces.size == 0:
        return None
    verts = np.asarray([[p[0], p[1], p[2]] for p in points], dtype=np.float64)
    rot, trans = world_rt(prim)
    return verts @ rot.T + trans, faces


def link_geometry(link_prim):
    """Stage-space visual geometry of one body: (verts (V, 3), faces (F, 3)) or None.

    Meshes under <link>/Visuals when it exists, else the body subtree minus Collisions.
    """
    visuals = link_prim.GetChild("Visuals")
    subtree = visuals if (visuals and visuals.IsValid()) else link_prim
    all_verts, all_faces, base = [], [], 0
    for prim in Usd.PrimRange(subtree):
        if prim.GetTypeName() != "Mesh":
            continue
        if "/Collisions" in str(prim.GetPath()):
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


def joint_of(link_prim):
    """The joint prim that is a direct child of ``link_prim``, or None."""
    for child in link_prim.GetChildren():
        if (
            str(child.GetTypeName()) in JOINT_TYPES
            or str(child.GetTypeName()) == "PhysicsFixedJoint"
        ):
            return child
    return None


def parse_asset(usd_path):
    """Read one Lightwheel USD into build_urdf's links + joints.

    Returns {"links", "joints", "root_key", "n_movable"}; link meshes are
    (verts (V, 3) float32 in the link frame, faces (F, 3) int64).
    """
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise SkipAsset("stage would not open")
    root_prim = stage.GetPrimAtPath("/root")
    if not root_prim or not root_prim.IsValid():
        raise SkipAsset("no /root prim")

    links = {}
    for child in root_prim.GetChildren():
        if child.HasAPI(UsdPhysics.RigidBodyAPI):
            links[str(child.GetPath())] = child
    if len(links) < 2:
        raise SkipAsset(f"{len(links)} rigid bod(y/ies); need >= 2")

    geometry = {path: link_geometry(prim) for path, prim in links.items()}
    if sum(1 for g in geometry.values() if g is not None) < 2:
        raise SkipAsset("fewer than 2 links carry visual geometry")

    joints, root_path = [], None
    for path, prim in links.items():
        jprim = joint_of(prim)
        if jprim is None:
            continue
        joint = UsdPhysics.Joint(jprim)
        b0 = joint.GetBody0Rel().GetTargets()
        type_name = str(jprim.GetTypeName())

        # A FixedJoint with an empty body0 welds this body to the world: the base link.
        if type_name == "PhysicsFixedJoint" and not b0:
            root_path = path
            continue

        parent = str(b0[0]) if b0 else None
        if parent is None or parent not in links or parent == path:
            logger.debug(
                "%s: joint on %s has an unusable body0 (%s)", usd_path, path, parent
            )
            continue

        rot_body, trans_body = world_rt(links[parent])
        rot_pure, proper = orthonormalize(rot_body)
        if not proper:
            logger.warning(
                "%s: parent of %s is mirrored; axis handedness may flip", usd_path, path
            )
        local_pos = np.asarray(
            joint.GetLocalPos0Attr().Get() or Gf.Vec3f(0, 0, 0), dtype=np.float64
        )
        local_rot = joint.GetLocalRot0Attr().Get() or Gf.Quatf(1, 0, 0, 0)
        frame = make_transform(
            rot_pure @ quat_to_matrix(local_rot), rot_body @ local_pos + trans_body
        )

        kind = JOINT_TYPES.get(type_name)
        if kind is None:
            joints.append(
                {
                    "name": safe_name(jprim.GetName() or f"fixed_{prim.GetName()}"),
                    "type": "fixed",
                    "parent_key": parent,
                    "child_key": path,
                    "frame": frame,
                    "axis": AXIS_VECTORS["X"],
                    "lower": None,
                    "upper": None,
                }
            )
            continue

        typed = (
            UsdPhysics.RevoluteJoint
            if kind == "revolute"
            else UsdPhysics.PrismaticJoint
        )(jprim)
        axis = AXIS_VECTORS.get(
            str(typed.GetAxisAttr().Get() or "X"), AXIS_VECTORS["X"]
        )
        lower, upper = typed.GetLowerLimitAttr().Get(), typed.GetUpperLimitAttr().Get()
        lower = float(lower) if lower is not None else None
        upper = float(upper) if upper is not None else None

        degenerate = (
            lower is None
            or upper is None
            or not (math.isfinite(lower) and math.isfinite(upper))
            or upper <= lower
        )
        if kind == "revolute":
            if degenerate or (upper - lower) > MAX_REVOLUTE_DEG:
                kind, lower, upper = "continuous", None, None
            else:
                lower, upper = math.radians(lower), math.radians(upper)
        elif degenerate:
            logger.debug(
                "%s: prismatic on %s has range [%s, %s], skipped",
                usd_path,
                path,
                lower,
                upper,
            )
            continue

        joints.append(
            {
                "name": safe_name(jprim.GetName() or f"joint_{prim.GetName()}"),
                "type": kind,
                "parent_key": parent,
                "child_key": path,
                "frame": frame,
                "axis": axis,
                "lower": lower,
                "upper": upper,
            }
        )

    seen, unique = set(), []
    for joint in joints:
        if joint["child_key"] in seen:
            logger.warning(
                "%s: %s has more than one parent joint; keeping the first",
                usd_path,
                joint["child_key"].rsplit("/", 1)[-1],
            )
            continue
        seen.add(joint["child_key"])
        unique.append(joint)
    joints = unique

    children = {j["child_key"] for j in joints}
    if root_path is None:
        rootless = [p for p in links if p not in children]
        if not rootless:
            raise SkipAsset("no world-anchored body and no rootless body")
        root_path = max(
            rootless, key=lambda p: 0 if geometry[p] is None else len(geometry[p][0])
        )
    if not any(j["type"] != "fixed" for j in joints):
        raise SkipAsset("no revolute/prismatic joint")

    for path in links:
        if path == root_path or path in children:
            continue
        joints.append(
            {
                "name": safe_name(f"fixed_{links[path].GetName()}"),
                "type": "fixed",
                "parent_key": root_path,
                "child_key": path,
                "frame": None,
                "axis": AXIS_VECTORS["X"],
                "lower": None,
                "upper": None,
            }
        )
        children.add(path)

    joints_by_child = {j["child_key"]: j for j in joints}
    link_frames = {root_path: np.eye(4)}
    remaining = set(links) - {root_path}
    while remaining:
        progressed = False
        for path in sorted(remaining):
            joint = joints_by_child.get(path)
            if joint is None or joint["parent_key"] not in link_frames:
                continue
            frame = joint["frame"]
            link_frames[path] = (
                link_frames[joint["parent_key"]] if frame is None else frame
            )
            remaining.discard(path)
            progressed = True
            break
        if not progressed:
            raise SkipAsset(f"{len(remaining)} link(s) unreachable from the root")

    out_links = {}
    for path, prim in links.items():
        entry = {"name": safe_name(prim.GetName()), "mesh": None}
        got = geometry[path]
        if got is not None:
            verts, faces = got
            verts = apply_transform(invert_transform(link_frames[path]), verts)
            entry["mesh"] = (verts.astype(np.float32), faces)
        out_links[path] = entry

    for joint in joints:
        joint["origin"] = (
            invert_transform(link_frames[joint["parent_key"]])
            @ link_frames[joint["child_key"]]
        )

    return {
        "links": out_links,
        "joints": joints,
        "root_key": root_path,
        "n_movable": sum(1 for j in joints if j["type"] != "fixed"),
    }


def write_asset(asset, out_dir, uid, source_rel):
    """Write model.urdf, one binary PLY per link and lightwheel_meta.json."""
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
    (out_dir / "lightwheel_meta.json").write_text(
        json.dumps(
            {
                "uid": uid,
                "source": source_rel,
                "n_links": len(asset["links"]),
                "n_joints": asset["n_movable"],
                "joint_types": sorted({j["type"] for j in asset["joints"]}),
            },
            indent=2,
        )
    )


def verify_asset(asset, out_dir, usd_path):
    """Compare the written URDF's rest-pose bounds and area with the source USD."""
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
    urdf.update_cfg({n: 0.0 for n, j in urdf.joint_map.items() if j.type != "fixed"})

    stage = Usd.Stage.Open(str(usd_path))
    expected = []
    for child in stage.GetPrimAtPath("/root").GetChildren():
        if not child.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        got = link_geometry(child)
        if got is not None:
            expected.append(trimesh.Trimesh(got[0], got[1], process=False))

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
    if len(got_meshes) != len(expected):
        raise AssertionError(f"{len(got_meshes)} link meshes != {len(expected)}")

    exp = np.concatenate([m.vertices for m in expected])
    got = np.concatenate([m.vertices for m in got_meshes])
    diag = float(np.linalg.norm(exp.max(0) - exp.min(0))) or 1.0
    atol = 1e-4 * diag
    for name, a, b in (
        ("min", got.min(0), exp.min(0)),
        ("max", got.max(0), exp.max(0)),
    ):
        if not np.allclose(a, b, atol=atol):
            raise AssertionError(
                f"rest-pose {name} mismatch (atol={atol:.2e}): {a} vs {b}"
            )
    area_got, area_exp = sum(m.area for m in got_meshes), sum(m.area for m in expected)
    if area_exp > 0 and abs(area_got - area_exp) / area_exp > 5e-3:
        raise AssertionError(f"surface area {area_got:.6g} vs {area_exp:.6g}")
    return True


def main():
    """Convert every <Asset>/<Asset>.usd under --src; returns 0 if any was written."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--src", required=True, help="root holding <Asset>/<Asset>.usd")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verify", action="store_true")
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

    usd_paths = sorted(src.glob("*/*.usd"))
    if args.limit:
        usd_paths = usd_paths[: args.limit]
    logger.info("found %d Lightwheel asset(s) under %s", len(usd_paths), src)

    n_ok = n_skip = n_fail = 0
    skips, failures = {}, []
    for i, usd_path in enumerate(usd_paths):
        uid = usd_path.parent.name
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
            write_asset(asset, out_dir, uid, str(usd_path.relative_to(src)))
            if args.verify:
                try:
                    verify_asset(asset, out_dir, usd_path)
                except Exception:
                    # A left-over model.urdf would count as done on resume.
                    shutil.rmtree(out_dir, ignore_errors=True)
                    raise
            n_ok += 1
        except SkipAsset as exc:
            n_skip += 1
            skips[str(exc)] = skips.get(str(exc), 0) + 1
            logger.debug("skip %s: %s", uid, exc)
        except Exception as exc:
            n_fail += 1
            failures.append((uid, repr(exc)))
            logger.warning("FAIL %s: %s", uid, exc)
            if args.verbose:
                traceback.print_exc()
        if (i + 1) % 25 == 0:
            logger.info(
                "%d/%d  ok=%d skip=%d fail=%d",
                i + 1,
                len(usd_paths),
                n_ok,
                n_skip,
                n_fail,
            )

    logger.info("done: ok=%d skip=%d fail=%d -> %s", n_ok, n_skip, n_fail, out)
    for reason, count in sorted(skips.items(), key=lambda kv: -kv[1]):
        logger.info("  skipped %4d  %s", count, reason)
    for uid, err in failures[:20]:
        logger.info("  failed  %s  %s", uid, err)
    return 0 if n_ok else 1


if __name__ == "__main__":
    sys.exit(main())
