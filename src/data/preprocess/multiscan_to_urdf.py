#!/usr/bin/env python3
"""Convert the MultiScan articulated-object benchmark (real iPad scans) into the repo's URDF corpus layout.

Source: articulated_objects.{train,val,test}.h5, one group per object: `pts` (N, 9: xyz, rgb, normal),
`faces` (F, 3) into pts, `part_instance_masks` (N,) with 0 = static and k = part k, attrs `partLabels`
(index 0 static), `motion_types` (0 revolute, 1 prismatic), `motion_axes`, `motion_origins`, `motion_ranges`
(lo, hi; radians or metres) and `motion_states` (the scanned joint value), one entry per part. Y-up metres, OBB
frame, scene crops. A face belongs to the majority part of its vertices; faces are flipped to agree with the
scanned vertex normals. The scan is the URDF rest pose, so the limits are the range relative to the state.
Every part hangs from the static link. Output: <out>/<group>/{model.urdf, assets/meshes/<link>.ply,
multiscan_meta.json}.

usage: python3 src/data/preprocess/multiscan_to_urdf.py --src <dir of the three h5> --out datasets/multiscan
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import h5py
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.data.preprocess.urdf_export import (
    RG,
    apply_transform,
    build_urdf,
    compact_mesh,
    invert_transform,
    make_transform,
    safe_name,
)

logger = logging.getLogger("multiscan")

MOTION_TYPES = {0: "revolute", 1: "prismatic"}
MIN_FACES = 10  # a part with fewer faces has no surface to sample


class SkipAsset(Exception):
    """Asset cannot become a valid multi-part URDF; counted, not fatal."""


def oriented_faces(pts, normals, faces):
    """faces (F, 3) with the winding flipped where the face normal disagrees with the scanned vertex normals."""
    v = pts[faces]  # (F, 3, 3)
    fn = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])  # (F, 3)
    agree = (fn * normals[faces].mean(axis=1)).sum(axis=1) >= 0  # (F,)
    out = faces.copy()
    out[~agree] = faces[~agree][:, [0, 2, 1]]
    return out


def parse_asset(group):
    """One h5 group -> build_urdf's links + joints (Z-up, metres)."""
    pts = group["pts"][()].astype(np.float64)  # (N, 9)
    xyz, normals = pts[:, :3], pts[:, 6:9]
    faces = group["faces"][()].astype(np.int64)  # (F, 3)
    mask = group["part_instance_masks"][()].astype(np.int64)  # (N,) 0 static, k part k
    labels = [str(l) for l in group.attrs["partLabels"]]  # index 0 static
    n_parts = int(group.attrs["numParts"])
    if n_parts < 1:
        raise SkipAsset("no movable part")
    if faces.max() >= len(xyz):
        raise SkipAsset("faces index past the points")
    faces = oriented_faces(xyz, normals, faces)

    # face part: the majority of its three vertex labels (ties: the first vertex)
    fl = mask[faces]  # (F, 3)
    face_part = np.where((fl[:, 0] == fl[:, 1]) | (fl[:, 0] == fl[:, 2]), fl[:, 0], np.where(fl[:, 1] == fl[:, 2], fl[:, 1], fl[:, 0]))  # fmt: skip

    geometry = {}
    for k in range(n_parts + 1):
        sel = faces[face_part == k]
        if len(sel) < MIN_FACES:
            continue
        geometry[k] = compact_mesh(xyz @ RG.T, sel)
    if 0 not in geometry:
        raise SkipAsset("the static part has no surface")
    if len(geometry) < 2:
        raise SkipAsset("fewer than 2 parts carry a surface")

    types = group["motion_types"][()]
    axes = group["motion_axes"][()]
    origins = group["motion_origins"][()]
    ranges = group["motion_ranges"][()]
    states = group["motion_states"][()]
    joints, n_movable = [], 0
    for k in range(1, n_parts + 1):
        if k not in geometry:
            continue
        kind = MOTION_TYPES.get(int(types[k - 1]))
        axis = RG @ np.asarray(axes[k - 1], dtype=np.float64)
        norm = float(np.linalg.norm(axis))
        if kind is None or norm < 1e-9:
            raise SkipAsset(f"part {k}: motion type {types[k - 1]} or degenerate axis")
        lo, hi = (float(v) for v in ranges[k - 1])
        state = float(states[k - 1])
        lower, upper = lo - state, hi - state
        if upper <= lower:
            raise SkipAsset(f"part {k}: empty range [{lo}, {hi}]")
        joints.append({"name": safe_name(f"joint_{labels[k]}_{k}"), "type": kind, "parent_key": 0, "child_key": k, "frame": make_transform(np.eye(3), RG @ np.asarray(origins[k - 1], dtype=np.float64)), "axis": axis / norm, "lower": lower, "upper": upper, "state": state})  # fmt: skip
        n_movable += 1

    links = {}
    for k in sorted(geometry):
        verts, fcs = geometry[k]
        frame = (
            np.eye(4)
            if k == 0
            else next(j["frame"] for j in joints if j["child_key"] == k)
        )
        links[k] = {"name": safe_name(f"{labels[k]}_{k}"), "mesh": (apply_transform(invert_transform(frame), verts).astype(np.float32), fcs)}  # fmt: skip
    for joint in joints:
        joint["origin"] = joint["frame"]  # the parent is the root
    return {"links": links, "joints": joints, "root_key": 0, "labels": {str(k): labels[k] for k in geometry}, "n_movable": n_movable}  # fmt: skip


def write_asset(asset, out_dir, uid, source_rel):
    """Write model.urdf, one binary PLY per link and multiscan_meta.json under out_dir."""
    mesh_dir = out_dir / "assets" / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for entry in asset["links"].values():
        verts, faces = entry["mesh"]
        trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(mesh_dir / f"{entry['name']}.ply", file_type="ply", encoding="binary")  # fmt: skip
    build_urdf(uid, asset["links"], asset["joints"]).write(out_dir / "model.urdf", encoding="utf-8", xml_declaration=True)  # fmt: skip
    (out_dir / "multiscan_meta.json").write_text(json.dumps({"uid": uid, "source": source_rel, "n_links": len(asset["links"]), "n_joints": asset["n_movable"], "joint_types": sorted({j["type"] for j in asset["joints"]}), "labels": asset["labels"], "scanned_state": {j["name"]: j["state"] for j in asset["joints"]}}, indent=2))  # fmt: skip


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument(
        "--src",
        required=True,
        help="directory holding articulated_objects.{train,val,test}.h5",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="test,val,train")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path(args.out)
    ok, skipped, failed, done = 0, 0, 0, 0
    for split in args.splits.split(","):
        with h5py.File(Path(args.src) / f"articulated_objects.{split}.h5", "r") as f:
            for uid in sorted(f.keys()):
                if args.limit and done >= args.limit:
                    break
                done += 1
                out_dir = out / uid
                if (out_dir / "model.urdf").exists() and not args.overwrite:
                    ok += 1
                    continue
                try:
                    asset = parse_asset(f[uid])
                    write_asset(asset, out_dir, uid, f"{split}:{uid}")
                    ok += 1
                except SkipAsset as exc:
                    skipped += 1
                    logger.info("skip %s: %s", uid, exc)
                except Exception as exc:  # noqa: BLE001
                    failed += 1
                    logger.warning("FAIL %s: %r", uid, exc)
                if done % 100 == 0:
                    logger.info("%d ok=%d skip=%d fail=%d", done, ok, skipped, failed)
    logger.info("done: ok=%d skipped=%d failed=%d", ok, skipped, failed)


if __name__ == "__main__":
    main()
