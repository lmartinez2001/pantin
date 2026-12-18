#!/usr/bin/env python3
"""Convert the ACD corpus (3dlg-hcvc/s2o) into the repo's URDF corpus layout.

Source: acd/art_anno/<id>.articulations.json + acd/mesh_parts/<id>/<id>_part_<pid>.glb,
Y-up, metres, radians. Joint frames keep world orientation at the annotated origin;
unlisted parts weld to an articulated connectivity neighbour, else to the root.
Output: <out>/<uid>/{model.urdf, assets/meshes/<link>.ply, acd_meta.json}.

usage: python3 src/data/preprocess/acd_to_urdf.py --src <raw> --out <corpus> --verify
"""

import argparse
import json
import logging
import os
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.data.preprocess.urdf_export import (  # noqa: E402
    RG,
    apply_transform,
    build_urdf,
    compact_mesh,
    invert_transform,
    make_transform,
    safe_name,
)

logger = logging.getLogger("acd")

JOINT_TYPES = {"translation": "prismatic", "rotation": "revolute"}


class SkipAsset(Exception):
    """Asset cannot become a valid multi-part URDF; counted, not fatal."""


def load_part_mesh(path):
    """Load one part GLB (Y-up) as (verts (V, 3), faces (F, 3) int64), or None."""
    mesh = trimesh.load(str(path), force="mesh", process=False)
    if not hasattr(mesh, "vertices"):
        return None
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        return None
    return compact_mesh(verts, faces)


def parse_asset(uid, anno_path, parts_dir):
    """Read one ACD object into build_urdf's links + joints (Z-up, metres).

    Returns {"links", "joints", "root_key", "labels", "n_movable"}; link meshes are
    (verts (V, 3) float32 in the link frame, faces (F, 3) int64).
    """
    anno = json.loads(Path(anno_path).read_text())
    data = anno.get("data") or {}
    parts = [p for p in (data.get("parts") or []) if p]
    if len(parts) < 2:
        raise SkipAsset(f"{len(parts)} annotated part(s); need >= 2")

    labels = {int(p["pid"]): str(p.get("label") or f"part{p['pid']}") for p in parts}
    articulations = data.get("articulations") or []
    if not articulations:
        raise SkipAsset("no articulation entry")

    connectivity = data.get("connectivity") or []

    def neighbours(pid):
        return (
            [int(n) for n in connectivity[pid]] if 0 <= pid < len(connectivity) else []
        )

    geometry = {}
    for pid in labels:
        path = parts_dir / f"{uid}_part_{pid}.glb"
        if not path.exists():
            continue
        try:
            got = load_part_mesh(path)
        except Exception as exc:
            logger.debug("%s part %d unreadable: %r", uid, pid, exc)
            continue
        if got is not None:
            geometry[pid] = got
    if len(geometry) < 2:
        raise SkipAsset(f"only {len(geometry)} part mesh(es) readable; need >= 2")

    joints = []
    articulated = set()
    for art in articulations:
        pid = int(art["pid"])
        kind = JOINT_TYPES.get(str(art.get("type")))
        if kind is None:
            logger.debug(
                "%s: unknown articulation type %r on pid %d", uid, art.get("type"), pid
            )
            continue
        if pid not in labels:
            continue
        base = art.get("base") or []
        parent = int(base[0]) if base else 1
        if parent not in labels or parent == pid:
            continue
        origin = RG @ np.asarray(art.get("origin") or [0.0, 0.0, 0.0], dtype=np.float64)
        axis = RG @ np.asarray(art.get("axis") or [1.0, 0.0, 0.0], dtype=np.float64)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-9:
            logger.debug("%s: degenerate axis on pid %d", uid, pid)
            continue
        axis = axis / norm
        lower, upper = art.get("rangeMin"), art.get("rangeMax")
        lower = float(lower) if lower is not None else None
        upper = float(upper) if upper is not None else None
        if (
            lower is None
            or upper is None
            or not (np.isfinite(lower) and np.isfinite(upper))
            or upper <= lower
        ):
            if kind == "revolute":
                kind, lower, upper = "continuous", None, None
            else:
                logger.debug(
                    "%s: prismatic pid %d has range [%s, %s], skipped",
                    uid,
                    pid,
                    lower,
                    upper,
                )
                continue
        joints.append(
            {
                "name": safe_name(f"joint_{labels[pid]}_{pid}"),
                "type": kind,
                "parent_key": parent,
                "child_key": pid,
                "frame": make_transform(np.eye(3), origin),
                "axis": axis,
                "lower": lower,
                "upper": upper,
            }
        )
        articulated.add(pid)

    if not joints:
        raise SkipAsset("no usable articulation after filtering")

    # URDF allows one parent per link; ACD sometimes articulates a pid twice.
    seen, unique = set(), []
    for joint in joints:
        if joint["child_key"] in seen:
            logger.warning(
                "%s: pid %s is articulated more than once; keeping the first entry",
                uid,
                joint["child_key"],
            )
            continue
        seen.add(joint["child_key"])
        unique.append(joint)
    joints = unique

    children = {j["child_key"] for j in joints}
    roots = [pid for pid in labels if pid not in children]
    if not roots:
        raise SkipAsset("every part is a joint child (cyclic annotation)")
    # Declared articulation base > part labelled "base" > most geometry.
    bases = [int(a["base"][0]) for a in articulations if a.get("base")]
    preferred = [p for p in roots if p in bases] or [
        p for p in roots if labels[p].lower() == "base"
    ]
    pool = preferred or roots
    root_key = max(pool, key=lambda p: len(geometry.get(p, ([],))[0]))

    # A handle welds to the drawer it sits on, not to the cabinet body.
    for pid in labels:
        if pid == root_key or pid in children:
            continue
        moving = [n for n in neighbours(pid) if n in articulated and n != pid]
        parent = moving[0] if moving else root_key
        joints.append(
            {
                "name": safe_name(f"fixed_{labels[pid]}_{pid}"),
                "type": "fixed",
                "parent_key": parent,
                "child_key": pid,
                "frame": None,
                "axis": np.array([1.0, 0.0, 0.0]),
                "lower": None,
                "upper": None,
            }
        )
        children.add(pid)

    joints_by_child = {j["child_key"]: j for j in joints}
    link_frames = {root_key: np.eye(4)}
    remaining = set(labels) - {root_key}
    while remaining:
        progressed = False
        for pid in sorted(remaining):
            joint = joints_by_child.get(pid)
            if joint is None or joint["parent_key"] not in link_frames:
                continue
            frame = joint["frame"]
            link_frames[pid] = (
                link_frames[joint["parent_key"]] if frame is None else frame
            )
            remaining.discard(pid)
            progressed = True
            break
        if not progressed:
            raise SkipAsset(f"{len(remaining)} part(s) unreachable from the root")

    links = {}
    for pid in sorted(labels):
        entry = {"name": safe_name(f"{labels[pid]}_{pid}"), "mesh": None}
        got = geometry.get(pid)
        if got is not None:
            verts, faces = got
            verts = verts @ RG.T
            verts = apply_transform(invert_transform(link_frames[pid]), verts)
            entry["mesh"] = (verts.astype(np.float32), faces)
        links[pid] = entry

    if sum(1 for e in links.values() if e["mesh"] is not None) < 2:
        raise SkipAsset("fewer than 2 links carry geometry")

    for joint in joints:
        parent_frame = link_frames[joint["parent_key"]]
        joint["origin"] = (
            invert_transform(parent_frame) @ link_frames[joint["child_key"]]
        )

    return {
        "links": links,
        "joints": joints,
        "root_key": root_key,
        "labels": labels,
        "n_movable": len(articulated),
    }


def write_asset(asset, out_dir, uid, source_rel):
    """Write model.urdf, one binary PLY per link and acd_meta.json under out_dir."""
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
    (out_dir / "acd_meta.json").write_text(
        json.dumps(
            {
                "uid": uid,
                "source": source_rel,
                "n_links": len(asset["links"]),
                "n_joints": sum(1 for j in asset["joints"] if j["type"] != "fixed"),
                "joint_types": sorted({j["type"] for j in asset["joints"]}),
                "labels": {str(k): v for k, v in asset["labels"].items()},
            },
            indent=2,
        )
    )


def verify_asset(asset, out_dir, uid, parts_dir):
    """Compare the written URDF's rest-pose bounds and area with the source GLBs."""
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

    expected = []
    for pid in asset["labels"]:
        path = parts_dir / f"{uid}_part_{pid}.glb"
        if not path.exists():
            continue
        try:
            got = load_part_mesh(path)
        except Exception:
            continue
        if got is not None:
            expected.append(trimesh.Trimesh(got[0] @ RG.T, got[1], process=False))
    if not expected:
        raise AssertionError("no source geometry to verify against")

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
    area_got = sum(m.area for m in got_meshes)
    area_exp = sum(m.area for m in expected)
    if area_exp > 0 and abs(area_got - area_exp) / area_exp > 5e-3:
        raise AssertionError(f"surface area {area_got:.6g} vs {area_exp:.6g}")
    return True


def main():
    """Convert every annotated asset under --src; returns 0 if any was written."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--src", required=True, help="root of the downloaded s2o tree (holds acd/)"
    )
    ap.add_argument("--out", required=True, help="output corpus root (datasets/acd)")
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

    anno_dir = src / "acd" / "art_anno"
    parts_root = src / "acd" / "mesh_parts"
    if not anno_dir.exists():
        raise SystemExit(
            f"{anno_dir} not found -- point --src at the s2o download root"
        )

    annos = sorted(anno_dir.glob("*.articulations.json"))
    if args.limit:
        annos = annos[: args.limit]
    logger.info("found %d ACD annotation(s) under %s", len(annos), anno_dir)

    n_ok = n_skip = n_fail = 0
    skips, failures = {}, []
    for i, anno_path in enumerate(annos):
        uid = anno_path.name[: -len(".articulations.json")]
        parts_dir = parts_root / uid
        out_dir = out / uid
        if (
            out_dir.exists()
            and not args.overwrite
            and (out_dir / "model.urdf").exists()
        ):
            n_ok += 1
            continue
        try:
            if not parts_dir.exists():
                raise SkipAsset("no mesh_parts directory")
            asset = parse_asset(uid, anno_path, parts_dir)
            write_asset(asset, out_dir, uid, str(anno_path.relative_to(src)))
            if args.verify:
                try:
                    verify_asset(asset, out_dir, uid, parts_dir)
                except Exception:
                    # A left-over model.urdf would count as done on resume.
                    shutil.rmtree(out_dir, ignore_errors=True)
                    raise
            n_ok += 1
        except SkipAsset as exc:
            n_skip += 1
            key = str(exc).split(";")[0]
            skips[key] = skips.get(key, 0) + 1
            logger.debug("skip %s: %s", uid, exc)
        except Exception as exc:
            n_fail += 1
            failures.append((uid, repr(exc)))
            logger.warning("FAIL %s: %s", uid, exc)
            if args.verbose:
                traceback.print_exc()
        if (i + 1) % 25 == 0:
            logger.info(
                "%d/%d  ok=%d skip=%d fail=%d", i + 1, len(annos), n_ok, n_skip, n_fail
            )

    logger.info("done: ok=%d skip=%d fail=%d -> %s", n_ok, n_skip, n_fail, out)
    for reason, count in sorted(skips.items(), key=lambda kv: -kv[1]):
        logger.info("  skipped %5d  %s", count, reason)
    for uid, err in failures[:20]:
        logger.info("  failed  %s  %s", uid, err)
    return 0 if n_ok else 1


if __name__ == "__main__":
    sys.exit(main())
