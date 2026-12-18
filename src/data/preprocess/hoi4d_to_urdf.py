#!/usr/bin/env python3
"""Convert the HOI4D CAD models (real objects scanned by photogrammetry) into the repo's URDF corpus layout.

Source: HOI4D_CAD_Model_for_release/articulated/<Category>/<id>/{mobility_v2.json, result.json, objs/new-N.obj}.
PartNet-Mobility annotation format: one node per part, joint 铰链 (revolute, limits a / b in degrees) or 滑动
(prismatic, limits in metres), 自由 / 沉重 / 静态 = root or fixed; `jointData.axis` origin and direction in the plain
obj frame, Z-up metres (laptop hinges run along y, safe and cabinet door hinges along z). The `-align.obj`
variants are another frame and scale and are ignored.
Output: <out>/<Category>_<id>/{model.urdf, assets/meshes/<link>.ply, hoi4d_meta.json}.

usage: python3 src/data/preprocess/hoi4d_to_urdf.py --src <raw>/articulated --out datasets/hoi4d --verify
"""

import argparse
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.data.preprocess.urdf_export import (
    apply_transform,
    build_urdf,
    compact_mesh,
    invert_transform,
    make_transform,
    safe_name,
)

logger = logging.getLogger("hoi4d")

JOINT_TYPES = {"铰链（旋转）": "revolute", "滑动": "prismatic"}
MAX_REVOLUTE_DEG = 360.0
UP = np.eye(3)  # the objs are already Z-up: no Y-up -> Z-up rotation


class SkipAsset(Exception):
    """Asset cannot become a valid multi-part URDF; counted, not fatal."""


def leaf_objs(result):
    """result.json tree -> {leaf part id: [obj stem, ...]}."""
    out = {}

    def walk(node):
        if "objs" in node:
            out[int(node["id"])] = list(node["objs"])
        for child in node.get("children", []):
            walk(child)

    for node in result:
        walk(node)
    return out


def load_objs(obj_dir, stems):
    """Concatenate objs/<stem>.obj (Y-up) -> (verts (V, 3), faces (F, 3) int64), or None."""
    verts, faces = [], []
    for stem in stems:
        path = obj_dir / f"{stem}.obj"
        if not path.exists():
            continue
        mesh = trimesh.load(str(path), force="mesh", process=False)
        if not hasattr(mesh, "vertices") or len(mesh.faces) == 0:
            continue
        faces.append(
            np.asarray(mesh.faces, dtype=np.int64) + sum(len(v) for v in verts)
        )
        verts.append(np.asarray(mesh.vertices, dtype=np.float64))
    if not verts:
        return None
    return compact_mesh(np.concatenate(verts), np.concatenate(faces))


def parse_asset(obj_dir):
    """One HOI4D object -> build_urdf's links + joints (Z-up, metres). Link meshes: (verts (V, 3) float32 in
    the link frame, faces (F, 3) int64)."""
    nodes = json.loads((obj_dir / "mobility_v2.json").read_text())
    objs_of = leaf_objs(json.loads((obj_dir / "result.json").read_text()))
    if len(nodes) < 2:
        raise SkipAsset(f"{len(nodes)} node(s); need >= 2")
    labels = {int(n["id"]): str(n.get("name") or f"part{n['id']}") for n in nodes}

    geometry = {}
    for n in nodes:
        stems = [s for p in n["parts"] for s in objs_of.get(int(p["id"]), [])]
        got = load_objs(obj_dir / "objs", stems)
        if got is not None:
            geometry[int(n["id"])] = got
    if len(geometry) < 2:
        raise SkipAsset(f"only {len(geometry)} node(s) carry geometry; need >= 2")

    roots = [int(n["id"]) for n in nodes if int(n["parent"]) == -1]
    if len(roots) != 1:
        raise SkipAsset(f"{len(roots)} root node(s)")
    root_key = roots[0]

    joints, n_movable = [], 0
    for n in nodes:
        nid, parent = int(n["id"]), int(n["parent"])
        if nid == root_key:
            continue
        if parent not in labels or parent == nid:
            raise SkipAsset(f"node {nid} has parent {parent}")
        kind = JOINT_TYPES.get(str(n.get("joint")))
        jd = n.get("jointData") or {}
        if kind is None or "axis" not in jd:
            joints.append({"name": safe_name(f"fixed_{labels[nid]}_{nid}"), "type": "fixed", "parent_key": parent, "child_key": nid, "frame": None, "axis": np.array([1.0, 0.0, 0.0]), "lower": None, "upper": None})  # fmt: skip
            continue
        origin = UP @ np.asarray(jd["axis"]["origin"], dtype=np.float64)
        axis = UP @ np.asarray(jd["axis"]["direction"], dtype=np.float64)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-9:
            raise SkipAsset(f"degenerate axis on node {nid}")
        axis = axis / norm
        limit = jd.get("limit") or {}
        a, b = limit.get("a"), limit.get("b")
        bounded = not limit.get("noLimit") and a is not None and b is not None
        lower, upper = (min(a, b), max(a, b)) if bounded else (None, None)
        if kind == "revolute" and bounded:
            if upper - lower >= MAX_REVOLUTE_DEG:
                bounded = False
            else:
                lower, upper = math.radians(lower), math.radians(upper)
        if not bounded:
            if kind == "prismatic":
                raise SkipAsset(f"prismatic node {nid} without limits")
            kind, lower, upper = "continuous", None, None
        elif upper <= lower:
            raise SkipAsset(f"node {nid}: empty range [{lower}, {upper}]")
        joints.append({"name": safe_name(f"joint_{labels[nid]}_{nid}"), "type": kind, "parent_key": parent, "child_key": nid, "frame": make_transform(np.eye(3), origin), "axis": axis, "lower": lower, "upper": upper})  # fmt: skip
        n_movable += 1
    if n_movable == 0:
        raise SkipAsset("no movable joint")

    joints_by_child = {j["child_key"]: j for j in joints}
    link_frames = {root_key: np.eye(4)}
    remaining = set(labels) - {root_key}
    while remaining:
        ready = [k for k in sorted(remaining) if joints_by_child[k]["parent_key"] in link_frames]  # fmt: skip
        if not ready:
            raise SkipAsset(f"{len(remaining)} node(s) unreachable from the root")
        for k in ready:
            frame = joints_by_child[k]["frame"]
            link_frames[k] = link_frames[joints_by_child[k]["parent_key"]] if frame is None else frame  # fmt: skip
            remaining.discard(k)

    links = {}
    for nid in sorted(labels):
        entry = {"name": safe_name(f"{labels[nid]}_{nid}"), "mesh": None}
        got = geometry.get(nid)
        if got is not None:
            verts, faces = got
            verts = apply_transform(invert_transform(link_frames[nid]), verts @ UP.T)
            entry["mesh"] = (verts.astype(np.float32), faces)
        links[nid] = entry
    for joint in joints:
        joint["origin"] = invert_transform(link_frames[joint["parent_key"]]) @ link_frames[joint["child_key"]]  # fmt: skip
    return {"links": links, "joints": joints, "root_key": root_key, "labels": labels, "n_movable": n_movable}  # fmt: skip


def write_asset(asset, out_dir, uid, source_rel):
    """Write model.urdf, one binary PLY per link and hoi4d_meta.json under out_dir."""
    mesh_dir = out_dir / "assets" / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for entry in asset["links"].values():
        if entry["mesh"] is None:
            continue
        verts, faces = entry["mesh"]
        trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(mesh_dir / f"{entry['name']}.ply", file_type="ply", encoding="binary")  # fmt: skip
    build_urdf(uid, asset["links"], asset["joints"]).write(out_dir / "model.urdf", encoding="utf-8", xml_declaration=True)  # fmt: skip
    (out_dir / "hoi4d_meta.json").write_text(json.dumps({"uid": uid, "source": source_rel, "n_links": len(asset["links"]), "n_joints": asset["n_movable"], "joint_types": sorted({j["type"] for j in asset["joints"]}), "labels": {str(k): v for k, v in asset["labels"].items()}}, indent=2))  # fmt: skip


def verify_asset(out_dir, obj_dir):
    """The written URDF's rest-pose bounds against the source objs rotated to Z-up."""
    from yourdfpy import URDF

    urdf = URDF.load(str(out_dir / "model.urdf"), build_scene_graph=True, load_meshes=True, force_mesh=True, filename_handler=lambda fname: str(out_dir / "assets" / "meshes" / Path(str(fname)).name))  # fmt: skip
    urdf.update_cfg({n: 0.0 for n, j in urdf.joint_map.items() if j.type != "fixed"})
    scene = urdf.scene
    got = np.concatenate([trimesh.transformations.transform_points(scene.geometry[scene.graph[n][1]].vertices, scene.graph[n][0]) for n in scene.graph.nodes_geometry])  # fmt: skip
    stems = [
        p.stem
        for p in (obj_dir / "objs").glob("new-*.obj")
        if not p.stem.endswith("-align")
    ]
    exp = load_objs(obj_dir / "objs", stems)[0] @ UP.T
    atol = 1e-4 * (float(np.linalg.norm(exp.max(0) - exp.min(0))) or 1.0)
    if not (np.allclose(got.min(0), exp.min(0), atol=atol) and np.allclose(got.max(0), exp.max(0), atol=atol)):  # fmt: skip
        raise AssertionError(
            f"bounds differ: {got.min(0)} {got.max(0)} vs {exp.min(0)} {exp.max(0)}"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--src", required=True, help="<raw>/articulated")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    src, out = Path(args.src), Path(args.out)
    dirs = sorted(p.parent for p in src.glob("*/*/mobility_v2.json"))
    if args.limit:
        dirs = dirs[: args.limit]
    ok, skipped, failed = 0, 0, 0
    for i, obj_dir in enumerate(dirs, 1):
        uid = f"{obj_dir.parent.name}_{obj_dir.name}"
        out_dir = out / uid
        if (out_dir / "model.urdf").exists() and not args.overwrite:
            ok += 1
            continue
        try:
            asset = parse_asset(obj_dir)
            write_asset(asset, out_dir, uid, str(obj_dir.relative_to(src)))
            if args.verify:
                verify_asset(out_dir, obj_dir)
            ok += 1
        except SkipAsset as exc:
            skipped += 1
            logger.info("skip %s: %s", uid, exc)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            logger.warning("FAIL %s: %r", uid, exc)
        if i % 50 == 0:
            logger.info(
                "%d/%d ok=%d skip=%d fail=%d", i, len(dirs), ok, skipped, failed
            )
    logger.info("done: ok=%d skipped=%d failed=%d", ok, skipped, failed)


if __name__ == "__main__":
    main()
