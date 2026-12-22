#!/usr/bin/env python3
"""Download and unpack the preprocessed Lightwheel benchmark from Hugging Face.

Fetches the WebDataset shards from ``LouisM2001/pantin-lightwheel`` (CC-BY-NC-4.0)
and unpacks all 243 assets (both precomputed ``<uid>.meta.json`` / ``<uid>.geom.npz``
and source ``model.urdf`` + ``assets/meshes/*.ply``) into ``datasets/lightwheel/<uid>/``.
"""

from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_REPO_ID = "LouisM2001/pantin-lightwheel"
DEFAULT_OUT_DIR = Path("datasets/lightwheel")


def _safe_dest(root: Path, rel: Path) -> Path:
    dest = (root / rel).resolve()
    root_resolved = root.resolve()
    if not dest.is_relative_to(root_resolved):
        raise ValueError(f"Refusing to write outside {root_resolved}: {rel}")
    return dest


def unpack_shards(shards_dir: Path, out_dir: Path) -> int:
    """Unpack ``lightwheel-*.tar`` WebDataset shards into ``out_dir/<uid>/``."""
    shards = sorted(shards_dir.glob("lightwheel-*.tar"))
    if not shards:
        raise FileNotFoundError(f"No lightwheel-*.tar shards found in {shards_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    uids: set[str] = set()
    for tar_path in shards:
        with tarfile.open(tar_path, "r") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                name = member.name.lstrip("./")
                if ".source/" in name:
                    uid, rel = name.split(".source/", 1)
                    dest = _safe_dest(out_dir, Path(uid) / rel)
                elif name.endswith((".meta.json", ".geom.npz")):
                    uid = name.split(".", 1)[0]
                    dest = _safe_dest(out_dir, Path(uid) / name)
                else:
                    continue
                uids.add(uid)
                dest.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is not None:
                    dest.write_bytes(src.read())
    return len(uids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help=f"Hugging Face dataset repository ID (default: {DEFAULT_REPO_ID}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Target corpus directory (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--shards-dir",
        type=Path,
        default=None,
        help="Optional local directory containing already-downloaded lightwheel-*.tar shards.",
    )
    args = parser.parse_args()

    shards_dir = (
        args.shards_dir
        if args.shards_dir is not None
        else Path(
            snapshot_download(
                args.repo_id,
                repo_type="dataset",
                allow_patterns=["lightwheel-*.tar"],
            )
        )
    )
    n_assets = unpack_shards(shards_dir, args.out)
    print(f"Unpacked {n_assets} Lightwheel assets into {args.out}")


if __name__ == "__main__":
    main()
