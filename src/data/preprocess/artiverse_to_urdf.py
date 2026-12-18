#!/usr/bin/env python3
"""Convert the Artiverse corpus (3dlg-hcvc/artiverse) into the repo's URDF layout.

Reads the per-model urdf_w_collider/<model_id>.urdf export (Z-up, metres, radians),
not the glTF + json pair, and re-lays it out: every <visual> origin and mesh scale
is baked into one PLY per link, joints are copied verbatim, collision and inertial
blocks are dropped. Multi-DoF joints arrive already split through a *_proxy link.
uid is <source>-<model_id>, the second half of the split.json key.
Output: <out>/<uid>/{model.urdf, assets/meshes/<link>.ply, artiverse_meta.json}.

usage: python3 src/data/preprocess/artiverse_to_urdf.py --src <raw> --out <corpus> --verify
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
from xml.etree import ElementTree as ET

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.data.preprocess.urdf_export import (
    apply_transform,
    build_urdf,
    compact_mesh,
    link_frame_from_joints,
    make_transform,
    safe_name,
)

logger = logging.getLogger("artiverse")

MOVABLE = ("revolute", "prismatic", "continuous")
KNOWN_TYPES = MOVABLE + ("fixed",)
# Largest-extent band in metres; outside it is reported as a unit slip, not rescaled.
EXTENT_WARN_M = (0.02, 12.0)


class SkipAsset(Exception):
    """Asset cannot become a valid multi-part URDF; counted, not fatal."""


def _floats(text, n, default):
    if text is None:
        return np.asarray(default, dtype=np.float64)
    vals = [float(v) for v in str(text).split()]
    if len(vals) != n:
        raise ValueError(f"expected {n} floats, got {text!r}")
    return np.asarray(vals, dtype=np.float64)


def origin_matrix(node):
    """``<origin xyz rpy>`` element -> (4, 4) transform; identity for None."""
    if node is None:
        return np.eye(4)
    xyz = _floats(node.get("xyz"), 3, [0.0, 0.0, 0.0])
    rpy = _floats(node.get("rpy"), 3, [0.0, 0.0, 0.0])
    rot = trimesh.transformations.euler_matrix(*rpy, axes="sxyz")[:3, :3]
    return make_transform(rot, xyz)


def load_visual_mesh(urdf_dir, mesh_node):
    """Load one <mesh> with its scale applied: (verts (V, 3), faces (F, 3)) or None."""
    filename = mesh_node.get("filename", "")
    path = (urdf_dir / filename).resolve()
    if not path.exists():
        raise FileNotFoundError(f"mesh not found: {filename}")
    mesh = trimesh.load(str(path), force="mesh", process=False)
    if not hasattr(mesh, "vertices"):
        return None
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        return None
    scale = mesh_node.get("scale")
    if scale:
        verts = verts * _floats(scale, 3, [1.0, 1.0, 1.0])
    return verts, faces


def parse_asset(urdf_path):
    """Read one Artiverse URDF export into build_urdf's links + joints.

    Returns {"links", "joints", "root_key", "n_movable", "n_multi_dof", "degenerate"};
    link meshes are (verts (V, 3) float64 in the link frame, faces (F, 3) int64).
    """
    urdf_dir = urdf_path.parent
    try:
        root = ET.parse(urdf_path).getroot()
    except ET.ParseError as exc:
        raise SkipAsset(f"unparseable URDF: {exc}") from exc

    links = {}
    for el in root.findall("link"):
        name = el.get("name")
        if not name:
            raise SkipAsset("link without a name")
        if name in links:
            raise SkipAsset(f"duplicate link name {name}")
        parts_v, parts_f, base = [], [], 0
        for visual in el.findall("visual"):
            mesh_node = visual.find("./geometry/mesh")
            if mesh_node is None:
                logger.warning(
                    "%s: %s has a non-mesh <visual>; ignored", urdf_path, name
                )
                continue
            got = load_visual_mesh(urdf_dir, mesh_node)
            if got is None:
                continue
            verts, faces = got
            verts = apply_transform(origin_matrix(visual.find("origin")), verts)
            parts_v.append(verts)
            parts_f.append(faces + base)
            base += len(verts)
        mesh = None
        if parts_v:
            mesh = compact_mesh(np.concatenate(parts_v), np.concatenate(parts_f))
        links[name] = {"name": safe_name(name), "mesh": mesh}
    if len(links) < 2:
        raise SkipAsset(f"{len(links)} link(s); need >= 2")
    if sum(1 for entry in links.values() if entry["mesh"] is not None) < 2:
        raise SkipAsset("fewer than 2 links carry visual geometry")

    joints, seen_children = [], set()
    n_degenerate = {"revolute->continuous": 0, "prismatic->fixed": 0}
    for el in root.findall("joint"):
        name, kind = el.get("name"), el.get("type")
        parent_el, child_el = el.find("parent"), el.find("child")
        if parent_el is None or child_el is None:
            raise SkipAsset(f"joint {name} without parent/child")
        parent, child = parent_el.get("link"), child_el.get("link")
        if parent not in links or child not in links:
            raise SkipAsset(f"joint {name} references an undeclared link")
        if child in seen_children:
            raise SkipAsset(f"link {child} has more than one parent joint")
        if kind not in KNOWN_TYPES:
            raise SkipAsset(f"unsupported joint type {kind!r}")
        seen_children.add(child)

        axis_el = el.find("axis")
        axis = _floats(
            axis_el.get("xyz") if axis_el is not None else None, 3, [1.0, 0.0, 0.0]
        )
        norm = float(np.linalg.norm(axis))
        if kind in MOVABLE and norm < 1e-9:
            raise SkipAsset(f"joint {name} has a zero axis")
        axis = axis / norm if norm > 0 else axis

        lower = upper = None
        limit = el.find("limit")
        if limit is not None:
            lower = float(limit.get("lower", "nan"))
            upper = float(limit.get("upper", "nan"))
        degenerate = (
            lower is None
            or upper is None
            or not (math.isfinite(lower) and math.isfinite(upper))
            or upper <= lower
        )
        if kind == "revolute" and degenerate:
            kind, lower, upper = "continuous", None, None
            n_degenerate["revolute->continuous"] += 1
        elif kind == "prismatic" and degenerate:
            kind, lower, upper = "fixed", None, None
            n_degenerate["prismatic->fixed"] += 1
        elif kind in ("continuous", "fixed"):
            lower = upper = None

        joints.append(
            {
                "name": safe_name(name),
                "type": kind,
                "parent_key": parent,
                "child_key": child,
                "origin": origin_matrix(el.find("origin")),
                "axis": axis,
                "lower": lower,
                "upper": upper,
                "original_type": el.get("artiverse_original_type"),
                "original_pid": el.get("artiverse_pid"),
            }
        )

    roots = [name for name in links if name not in seen_children]
    if len(roots) != 1:
        raise SkipAsset(f"{len(roots)} rootless link(s), expected exactly 1")
    root_key = roots[0]
    joints_by_child = {j["child_key"]: j for j in joints}
    for name in links:
        seen, cur = set(), name
        while cur != root_key:
            if cur in seen or cur not in joints_by_child:
                raise SkipAsset(f"link {name} not connected to the root")
            seen.add(cur)
            cur = joints_by_child[cur]["parent_key"]
    if not any(j["type"] in MOVABLE for j in joints):
        raise SkipAsset("no revolute/prismatic/continuous joint")

    return {
        "links": links,
        "joints": joints,
        "root_key": root_key,
        "n_movable": sum(1 for j in joints if j["type"] in MOVABLE),
        # One annotated multi-DoF joint is several URDF joints sharing a pid.
        "n_multi_dof": len(
            {j["original_pid"] or j["name"] for j in joints if j["original_type"]}
        ),
        "degenerate": n_degenerate,
    }


def rest_pose_meshes(asset):
    """Every link mesh with geometry as a Trimesh in the root (rest-pose) frame."""
    joints_by_child = {j["child_key"]: j for j in asset["joints"]}
    out = []
    for key, entry in asset["links"].items():
        if entry["mesh"] is None:
            continue
        frame = link_frame_from_joints(asset["root_key"], key, joints_by_child)
        verts, faces = entry["mesh"]
        out.append(trimesh.Trimesh(apply_transform(frame, verts), faces, process=False))
    return out


def write_asset(
    asset, out_dir, uid, category, source, model_id, source_rel, split_role, glb_ratio
):
    """Write model.urdf, per-link PLYs and artiverse_meta.json under out_dir.

    Returns the rest-pose extents [x, y, z] in metres.
    """
    mesh_dir = out_dir / "assets" / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for entry in asset["links"].values():
        if entry["mesh"] is None:
            continue
        verts, faces = entry["mesh"]
        trimesh.Trimesh(
            vertices=verts.astype(np.float32), faces=faces, process=False
        ).export(mesh_dir / f"{entry['name']}.ply", file_type="ply", encoding="binary")
    build_urdf(uid, asset["links"], asset["joints"]).write(
        out_dir / "model.urdf", encoding="utf-8", xml_declaration=True
    )
    extents = np.concatenate([m.vertices for m in rest_pose_meshes(asset)])
    extents = (extents.max(0) - extents.min(0)).tolist()
    (out_dir / "artiverse_meta.json").write_text(
        json.dumps(
            {
                "uid": uid,
                "category": category,
                "source": source,
                "model_id": model_id,
                "split": split_role,
                "source_urdf": source_rel,
                "n_links": len(asset["links"]),
                "n_links_with_geometry": sum(
                    1 for e in asset["links"].values() if e["mesh"] is not None
                ),
                "n_joints": asset["n_movable"],
                "n_multi_dof_joints": asset["n_multi_dof"],
                "joint_types": sorted({j["type"] for j in asset["joints"]}),
                "degenerate_limits": asset["degenerate"],
                "extent_m": [round(float(v), 6) for v in extents],
                "units": "m",
                "up_axis": "z",
                "glb_extent_ratio": None if glb_ratio is None else round(glb_ratio, 5),
            },
            indent=2,
        )
    )
    return extents


def glb_scale_ratio(asset, model_dir, model_id):
    """Isotropic ratio of the (Y-up) segmented glTF's extents over the parsed rest pose.

    Raises on anisotropic ratios (up-axis slip) or a ratio outside [0.5, 2] (unit slip);
    a small uniform difference is recorded in the meta. None without a glTF.
    """
    glb = model_dir / f"{model_id}.segmented.glb"
    if not glb.exists():
        return None
    scene = trimesh.load(str(glb), force="scene", process=False)
    ext_glb = np.asarray(scene.extents, dtype=np.float64)[[0, 2, 1]]
    pts = np.concatenate([m.vertices for m in rest_pose_meshes(asset)])
    ext_urdf = pts.max(0) - pts.min(0)
    ratios = ext_glb / np.maximum(ext_urdf, 1e-9)
    if ratios.max() / max(ratios.min(), 1e-9) > 1.05:
        raise AssertionError(
            f"glTF extents (Y-up->Z-up) {ext_glb} vs URDF {ext_urdf}: anisotropic, "
            f"up-axis differs"
        )
    ratio = float(np.median(ratios))
    if not (0.5 <= ratio <= 2.0):
        raise AssertionError(
            f"glTF extents (Y-up->Z-up) {ext_glb} vs URDF {ext_urdf}: x{ratio:.3g}, "
            f"units differ"
        )
    return ratio


def verify_asset(asset, out_dir, urdf_path):
    """Compare rest-pose bounds and area: parsed vs source URDF, written vs parsed."""
    from yourdfpy import URDF

    def scene_meshes(scene):
        return [
            trimesh.Trimesh(
                trimesh.transformations.transform_points(
                    scene.geometry[scene.graph[node][1]].vertices, scene.graph[node][0]
                ),
                scene.geometry[scene.graph[node][1]].faces,
                process=False,
            )
            for node in scene.graph.nodes_geometry
        ]

    def compare(label, got_meshes, exp_meshes, area=True):
        exp = np.concatenate([m.vertices for m in exp_meshes])
        got = np.concatenate([m.vertices for m in got_meshes])
        diag = float(np.linalg.norm(exp.max(0) - exp.min(0))) or 1.0
        atol = 1e-4 * diag
        for name, a, b in (
            ("min", got.min(0), exp.min(0)),
            ("max", got.max(0), exp.max(0)),
        ):
            if not np.allclose(a, b, atol=atol):
                raise AssertionError(
                    f"{label}: rest-pose {name} mismatch (atol={atol:.2e}): {a} vs {b}"
                )
        if area:
            area_got = sum(m.area for m in got_meshes)
            area_exp = sum(m.area for m in exp_meshes)
            if area_exp > 0 and abs(area_got - area_exp) / area_exp > 5e-3:
                raise AssertionError(
                    f"{label}: surface area {area_got:.6g} vs {area_exp:.6g}"
                )

    ours = rest_pose_meshes(asset)

    theirs = URDF.load(
        str(urdf_path), build_scene_graph=True, load_meshes=True, force_mesh=True
    )
    theirs.update_cfg(
        {n: 0.0 for n, j in theirs.joint_map.items() if j.type != "fixed"}
    )
    compare("source URDF", ours, scene_meshes(theirs.scene))

    written = URDF.load(
        str(out_dir / "model.urdf"),
        build_scene_graph=True,
        load_meshes=True,
        force_mesh=True,
        filename_handler=lambda fname: str(
            out_dir / "assets" / "meshes" / Path(str(fname)).name
        ),
    )
    written.update_cfg(
        {n: 0.0 for n, j in written.joint_map.items() if j.type != "fixed"}
    )
    got = scene_meshes(written.scene)
    if len(got) != len(ours):
        raise AssertionError(f"written URDF: {len(got)} link meshes != {len(ours)}")
    compare("written URDF", got, ours)

    return True


def split_roles(split_json):
    """``<source>-<model_id>`` -> train/val/test from Artiverse's split.json."""
    if not split_json:
        return {}
    data = json.loads(Path(split_json).read_text())
    return {key.split("/", 1)[1]: role for role, keys in data.items() for key in keys}


def main():
    """Convert every URDF export under --src; returns 0 if any asset was written."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--src", required=True, help="Artiverse root (data/, split.json)")
    ap.add_argument("--out", required=True, help="output corpus root")
    ap.add_argument("--split-json", default=None, help="default <src>/split.json")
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
    data_dir = src / "data" if (src / "data").is_dir() else src
    split_json = args.split_json or (
        src / "split.json" if (src / "split.json").exists() else None
    )
    roles = split_roles(split_json)

    urdf_paths = sorted(data_dir.glob("*/*/*/urdf_w_collider/*.urdf"))
    if args.limit:
        urdf_paths = urdf_paths[: args.limit]
    logger.info("found %d Artiverse URDF export(s) under %s", len(urdf_paths), data_dir)

    n_ok = n_skip = n_fail = 0
    skips, failures, odd_extents, scale_mismatch = {}, [], [], []
    for i, urdf_path in enumerate(urdf_paths):
        model_dir = urdf_path.parent.parent
        model_id, source, category = (
            model_dir.name,
            model_dir.parent.name,
            model_dir.parent.parent.name,
        )
        uid = f"{source}-{model_id}"
        out_dir = out / uid
        if (
            out_dir.exists()
            and not args.overwrite
            and (out_dir / "model.urdf").exists()
        ):
            n_ok += 1
            continue
        try:
            asset = parse_asset(urdf_path)
            glb_ratio = (
                glb_scale_ratio(asset, model_dir, model_id) if args.verify else None
            )
            if glb_ratio is not None and abs(glb_ratio - 1.0) > 0.02:
                scale_mismatch.append((uid, round(glb_ratio, 4)))
            extents = write_asset(
                asset,
                out_dir,
                uid,
                category,
                source,
                model_id,
                str(urdf_path.relative_to(src)),
                roles.get(uid),
                glb_ratio,
            )
            if not (EXTENT_WARN_M[0] <= max(extents) <= EXTENT_WARN_M[1]):
                odd_extents.append((uid, [round(v, 3) for v in extents]))
            if args.verify:
                try:
                    verify_asset(asset, out_dir, urdf_path)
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
        if (i + 1) % 100 == 0:
            logger.info(
                "%d/%d  ok=%d skip=%d fail=%d",
                i + 1,
                len(urdf_paths),
                n_ok,
                n_skip,
                n_fail,
            )

    logger.info("done: ok=%d skip=%d fail=%d -> %s", n_ok, n_skip, n_fail, out)
    for reason, count in sorted(skips.items(), key=lambda kv: -kv[1]):
        logger.info("  skipped %5d  %s", count, reason)
    for uid, err in failures[:20]:
        logger.info("  failed  %s  %s", uid, err)
    if odd_extents:
        logger.warning(
            "%d asset(s) have a largest extent outside %s m (check their units): %s",
            len(odd_extents),
            EXTENT_WARN_M,
            odd_extents[:10],
        )
    if scale_mismatch:
        logger.warning(
            "%d asset(s) where the segmented glTF and the URDF export differ by a "
            "uniform scale of more than 2%% (URDF kept; ratio in artiverse_meta.json): %s",
            len(scale_mismatch),
            scale_mismatch[:10],
        )
    return 0 if n_ok else 1


if __name__ == "__main__":
    sys.exit(main())
