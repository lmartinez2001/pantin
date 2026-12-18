#!/usr/bin/env python3
"""Write the pose-invariant <uid>.meta.json / <uid>.geom.npz of every asset (format: src/data/precomputed.py).

uv run python scripts/py/precompute_dataset.py --dataset articraft --split <list.json> [--limit N]
uv run python scripts/py/precompute_dataset.py --group particulate    # every list of configs/data_list/particulate/
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from src.data.loaders.factory import CORPORA, parse_list_name
from src.data.precomputed import is_precomputed, load_asset, same_topology, write_asset
from src.data.urdf_asset import asset_from_urdf

LIST_ROOT = Path("configs/data_list")


def group_jobs(group):
    """(corpus, list path) for every <corpus>_<role>.json of configs/data_list/<group>/."""
    jobs = []
    for path in sorted((LIST_ROOT / group).glob("*.json")):
        parsed = parse_list_name(path.name)
        if parsed is None:
            raise ValueError(f"{path}: not a <corpus>_<role>.json list")
        jobs.append((parsed[0], str(path)))
    if not jobs:
        raise FileNotFoundError(f"no list under {LIST_ROOT / group}")
    return jobs


def live_asset(loader, data_path, uid):
    """The asset rebuilt from <data_path>/<uid>'s URDF by the corpus loader class."""
    return asset_from_urdf(data_path / uid, uid, loader.URDF_FILENAME, loader.MESH_DIR, loader.DATASET_NAME)  # fmt: skip


def verify_one(loader, data_path, uid):
    """Problems between the asset on disk and the one rebuilt from the URDF; [] if they agree."""
    disk, live = load_asset(data_path / uid, uid), live_asset(loader, data_path, uid)
    problems = []
    if not same_topology(disk.meta["metadata"], live.meta["metadata"]):
        problems.append("topology differs")
    for key in ("kinematic_distance", "joint_origin", "joint_axis", "theta_min", "theta_max", "joint_class"):  # fmt: skip
        if not np.allclose(getattr(disk, key), getattr(live, key), atol=1e-6):
            problems.append(f"{key} differs")
    if [l.link_name for l in disk.links] != [l.link_name for l in live.links]:
        return problems + ["mesh links differ"]
    for a, b in zip(disk.links, live.links):
        for key in ("vertices", "faces", "face_cdf", "face_normals", "rest_transform"):
            x, y = getattr(a, key), getattr(b, key)
            if x.shape != y.shape or not np.allclose(x, y, atol=1e-5):
                problems.append(f"{a.link_name}: {key} differs")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(CORPORA), help="one corpus")
    ap.add_argument(
        "--split", help="split json of uids; omit for every asset directory"
    )
    ap.add_argument("--group", help="every list of configs/data_list/<group>/")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--verify-sample", type=int, default=3, help="written assets to verify afterwards")  # fmt: skip
    args = ap.parse_args()

    if args.group:
        jobs = group_jobs(args.group)
    elif args.dataset:
        jobs = [(args.dataset, args.split)]
    else:
        raise SystemExit("pass --dataset or --group")

    grand_ok = grand_fail = grand_skip = 0
    for name, split in jobs:
        loader, data_path = CORPORA[name]
        data_path = Path(data_path)
        if split:
            uids = [str(u) for u in json.loads(Path(split).read_text())]
        else:
            uids = sorted(p.name for p in data_path.iterdir() if (p / loader.URDF_FILENAME).exists())  # fmt: skip
        if args.limit:
            uids = uids[: args.limit]
        print(f"\n=== {name} :: {split or 'full corpus'} :: {len(uids)} assets ===", flush=True)  # fmt: skip

        if args.verify_only:
            bad = 0
            for uid in uids:
                try:
                    problems = verify_one(loader, data_path, uid)
                except Exception as exc:
                    problems = [f"{type(exc).__name__}: {exc}"]
                if problems:
                    bad += 1
                    print(f"  MISMATCH {uid}: {'; '.join(problems[:3])}", flush=True)
            print(f"  verified {len(uids) - bad}/{len(uids)}")
            grand_fail += bad
            grand_ok += len(uids) - bad
            continue

        t0 = time.perf_counter()
        ok = fail = skip = 0
        for i, uid in enumerate(uids):
            if not args.overwrite and is_precomputed(data_path / uid, uid):
                skip += 1
                continue
            try:
                write_asset(data_path / uid, live_asset(loader, data_path, uid))
                ok += 1
            except Exception as exc:
                fail += 1
                print(f"  FAILED {uid}: {type(exc).__name__}: {exc}", flush=True)
                if os.environ.get("PRECOMPUTE_TRACE"):
                    traceback.print_exc()
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(uids)}  ok={ok} skip={skip} fail={fail}", flush=True)  # fmt: skip
        print(f"  done: ok={ok} skipped={skip} failed={fail} in {time.perf_counter() - t0:.1f}s")  # fmt: skip
        grand_ok, grand_fail, grand_skip = grand_ok + ok, grand_fail + fail, grand_skip + skip  # fmt: skip

        for uid in [u for u in uids if is_precomputed(data_path / u, u)][: args.verify_sample]:  # fmt: skip
            problems = verify_one(loader, data_path, uid)
            print(f"  verify {uid}: {'OK' if not problems else 'MISMATCH: ' + '; '.join(problems[:3])}", flush=True)  # fmt: skip
            grand_fail += bool(problems)

    print(f"\ntotal: ok={grand_ok} skipped={grand_skip} failed={grand_fail}")
    return 1 if grand_fail else 0


if __name__ == "__main__":
    sys.exit(main())
