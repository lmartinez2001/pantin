"""CLI inference: checkpoint -> per-object part labels, kinematic tree, joints, and bounds.

Supports both dataset evaluation splits (`--split`, `--index`) and standalone point clouds
(`--input <file.ply|.npy|.npz>`). Outputs one compressed `.npz` per object.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data.loaders import factory
from src.data.loaders.augmentation import normalize_bbox
from src.data.loaders.collate import collate_samples
from src.inference import (
    available_methods,
    cluster_features_full,
    decode_world_boundaries,
    infer_bounds,
    infer_kinematic_tree,
    predict_part_joints,
    readout_part_joints,
)
from src.inference.bounds import clamp_slide_roots
from src.inference.clustering.base import densify_labels
from src.inference.features import to_numpy
from src.joints import DEFAULT_CLOUD_SEED, JOINT_FIXED, JOINT_REVOLUTE
from src.model.inference import encode_sample, gt_part_count, load_model


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments; trailing `opts` are Hydra overrides as in `train.py`."""
    parser = argparse.ArgumentParser(description="Run Pantin articulation inference.")
    parser.add_argument("--config-file", "-c", default="configs/config.yaml")
    parser.add_argument("--ckpt", required=True, help="Lightning checkpoint to load.")
    parser.add_argument(
        "--input",
        default=None,
        help="Optional standalone point cloud (.ply, .npy, or .npz) instead of a dataset split.",
    )
    parser.add_argument("--output-dir", default="predictions")
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument(
        "--index", type=int, default=None, help="Run one dataset index."
    )
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--num-clusters",
        default="metadata",
        help="Number of parts ('metadata' for GT count on datasets, or an integer).",
    )
    parser.add_argument(
        "--clustering-method",
        choices=sorted(available_methods()),
        default="kmeans",
        help="Clusterer for per-point triplane features.",
    )
    parser.add_argument(
        "--root-strategy",
        choices=["largest", "min_twist"],
        default="min_twist",
        help="Root part selection rule: smallest mean twist norm or largest cluster.",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--bounds-step", type=float, default=0.02)
    parser.add_argument("--bounds-max-steps", type=int, default=100)
    parser.add_argument(
        "--no-postprocess",
        action="store_true",
        help="Disable canonical joint/limit readout rules (one-static, axis-snap, mount-normal, slide-clamp).",
    )
    parser.add_argument(
        "--single-npz", action="store_true", help="Store an entire batch in one .npz."
    )
    parser.add_argument(
        "opts", nargs=argparse.REMAINDER, help="Hydra overrides, as in train.py."
    )
    return parser.parse_args()


def _validate_args(args: argparse.Namespace) -> None:
    if not Path(args.ckpt).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")
    if args.input is not None and not Path(args.input).is_file():
        raise FileNotFoundError(f"Input point cloud not found: {args.input}")
    if args.input is not None and args.num_clusters == "metadata":
        raise ValueError(
            "--num-clusters must be an integer (or use a K-free --clustering-method) with --input"
        )
    if args.num_clusters != "metadata":
        n_clusters = int(args.num_clusters)
        if n_clusters < 1:
            raise ValueError(f"--num-clusters must be >= 1, got {n_clusters}")
    if args.bounds_step <= 0 or args.bounds_max_steps < 1:
        raise ValueError(
            f"--bounds-step ({args.bounds_step}) must be > 0 and "
            f"--bounds-max-steps ({args.bounds_max_steps}) >= 1"
        )


def resolve_num_clusters(value: str | int, sample: dict[str, Any]) -> int:
    """Resolve `--num-clusters` to an integer (`'metadata'` reads GT part count)."""
    return gt_part_count(sample) if value == "metadata" else int(value)


def jsonable_metadata(sample: dict[str, Any]) -> dict[str, Any]:
    """Extract non-tensor sample fields into a JSON-serializable dict."""
    metadata: dict[str, Any] = {}
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            continue
        try:
            json.dumps(value)
            metadata[key] = value
        except TypeError:
            metadata[key] = str(value)
    return metadata


def _estimate_normals(points: np.ndarray, k: int = 32) -> np.ndarray:
    """Estimate unit outward-oriented surface normals `(N, 3)` by local kNN PCA."""
    from scipy.spatial import cKDTree

    neighbors = points[cKDTree(points).query(points, k=min(k, len(points)))[1]]
    centered = neighbors - neighbors.mean(1, keepdims=True)
    normals = np.linalg.eigh(np.einsum("nki,nkj->nij", centered, centered))[1][:, :, 0]
    outward = points - points.mean(axis=0, keepdims=True)
    return (
        normals * np.where((normals * outward).sum(1, keepdims=True) < 0, -1.0, 1.0)
    ).astype(np.float32)


def load_cloud_sample(path: str | Path) -> dict[str, Any]:
    """Load a `.ply`, `.npy`, or `.npz` point cloud into a normalized sample dict."""
    cloud_path = Path(path)
    suffix = cloud_path.suffix.lower()
    normals: np.ndarray | None = None
    if suffix == ".ply":
        import trimesh

        geom = trimesh.load(cloud_path, process=False)
        if isinstance(geom, trimesh.Trimesh):
            points = np.asarray(geom.vertices, dtype=np.float32)
            normals = np.asarray(geom.vertex_normals, dtype=np.float32)
        else:
            points = np.asarray(geom.vertices, dtype=np.float32)
            if hasattr(geom, "vertex_normals") and len(geom.vertex_normals) == len(
                points
            ):
                normals = np.asarray(geom.vertex_normals, dtype=np.float32)
    elif suffix == ".npy":
        arr = np.load(cloud_path)
        if arr.ndim != 2 or arr.shape[1] not in (3, 6):
            raise ValueError(
                f"Expected .npy array of shape (N, 3) or (N, 6), got {arr.shape}"
            )
        points = arr[:, :3].astype(np.float32)
        normals = arr[:, 3:6].astype(np.float32) if arr.shape[1] == 6 else None
    elif suffix == ".npz":
        data = np.load(cloud_path)
        key = "pc" if "pc" in data else "points"
        if key not in data:
            raise ValueError(f"{cloud_path}: expected 'pc' or 'points' key in .npz")
        points = np.asarray(data[key], dtype=np.float32)
        normals = (
            np.asarray(data["normals"], dtype=np.float32) if "normals" in data else None
        )
    else:
        raise ValueError(
            f"Unsupported input format {suffix!r}: expected .ply, .npy, or .npz"
        )

    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"Expected non-empty (N, 3) cloud, got {points.shape}")
    center, scale = normalize_bbox(points.astype(np.float64))
    pc_norm = ((points.astype(np.float64) - center) * scale).astype(np.float32)
    if normals is None:
        normals = _estimate_normals(pc_norm)
    return {
        "uid": cloud_path.stem,
        "pc": torch.from_numpy(pc_norm),
        "normals": torch.from_numpy(normals),
        "norm_center": torch.from_numpy(center.astype(np.float32)),
        "norm_scale": torch.tensor(scale, dtype=torch.float32),
    }


def predict_sample(
    model: Any,
    sample: dict[str, Any],
    n_clusters: int,
    clustering_method: str,
    bounds_step: float,
    bounds_max_steps: int,
    device: str | torch.device,
    root_strategy: str = "min_twist",
    postprocess: bool = True,
) -> dict[str, np.ndarray]:
    """Run full inference on one normalized cloud: encode, cluster, tree, joints, and bounds."""
    pc = sample["pc"].to(device=device, dtype=torch.float32)
    normals = sample.get("normals")
    if normals is not None:
        normals = normals.to(device=device, dtype=torch.float32)
    encoded = encode_sample(model, pc, normals)

    clustering = cluster_features_full(
        encoded["point_features"],
        n_clusters=n_clusters,
        normalize=True,
        method=clustering_method,
        points=pc,
        twists=encoded["twists"],
    )
    labels = clustering.labels
    dense, _ = densify_labels(labels)
    pc_np = to_numpy(pc)
    twists_np = to_numpy(encoded["twists"])
    normals_np = None if normals is None else to_numpy(normals)

    if postprocess:
        joints = readout_part_joints(pc_np, twists_np, dense, normals=normals_np)
    else:
        joints = predict_part_joints(pc_np, twists_np, dense)

    tree = infer_kinematic_tree(
        pc,
        encoded["point_features"],
        encoded["twists"],
        labels,
        root_strategy=root_strategy,
    )
    if model.barrier_head is not None:
        bounds = infer_bounds(
            model.barrier_head,
            model.transport,
            encoded["embeddings"],
            encoded["twists"],
            labels,
            joints["types"],
            norm_scale=to_numpy(sample["norm_scale"]),
            step=bounds_step,
            max_steps=bounds_max_steps,
        )
        if postprocess:
            # Apply the paper's slide travel clamp in normalized units before decoding world poses.
            norm_scale = float(to_numpy(sample["norm_scale"]).reshape(()))
            raw_roots = np.stack(
                [bounds["theta_lower"], bounds["theta_upper"]], axis=-1
            ).astype(np.float64)
            is_prism = joints["types"] != JOINT_REVOLUTE
            is_fixed = joints["types"] == JOINT_FIXED
            norm_roots = np.where(
                (is_prism & ~is_fixed)[:, None], raw_roots * norm_scale, raw_roots
            )
            clamped = clamp_slide_roots(
                norm_roots, joints["types"], pc_np, dense, joints["axis_dir"]
            )
            rescaled = np.where(
                (is_prism & ~is_fixed)[:, None], clamped / norm_scale, clamped
            )
            bounds["theta_lower"] = rescaled[:, 0].astype(np.float32)
            bounds["theta_upper"] = rescaled[:, 1].astype(np.float32)
    else:
        part_ids = np.asarray(tree["part_ids"])
        bounds = {
            "part_ids": part_ids,
            "joint_types": joints["types"],
            "theta_lower": np.zeros(len(part_ids), dtype=np.float32),
            "theta_upper": np.zeros(len(part_ids), dtype=np.float32),
            "terminal_lower_score": np.zeros(len(part_ids), dtype=np.float32),
            "terminal_upper_score": np.zeros(len(part_ids), dtype=np.float32),
        }

    root_part_id = tree["part_ids"][int(tree["root_index"])]
    world_boundaries = decode_world_boundaries(
        points=pc_np,
        labels=labels,
        part_ids=bounds["part_ids"],
        part_twists=tree["twists"],
        joint_types=joints["types"],
        axis_dir=joints["axis_dir"],
        axis_point=joints["axis_point"],
        theta_lower=bounds["theta_lower"],
        theta_upper=bounds["theta_upper"],
        norm_center=to_numpy(sample["norm_center"]),
        norm_scale=to_numpy(sample["norm_scale"]),
        root_part_id=root_part_id,
    )

    arrays: dict[str, np.ndarray] = {
        "pc": pc_np,
        "norm_center": to_numpy(sample["norm_center"]),
        "norm_scale": to_numpy(sample["norm_scale"]),
        "point_labels": labels,
        "point_embeddings": to_numpy(encoded["embeddings"])
        if encoded["embeddings"] is not None
        else np.zeros((0, 0), dtype=np.float32),
        "point_twists": twists_np,
        "clustering_space": np.asarray("triplane_features"),
        "root_strategy": np.asarray(root_strategy),
        "part_ids": tree["part_ids"],
        "part_centroids": tree["centroids"],
        "part_feature_centroids": tree["feature_centroids"],
        "part_twists": tree["twists"],
        "part_screws": joints["screws"],
        "part_counts": tree["counts"],
        "tree_edges": tree["tree_edges"],
        "tree_edges_undirected": tree["tree_edges_undirected"],
        "tree_root_index": tree["root_index"],
        "bounds_part_ids": bounds["part_ids"],
        "theta_lower": bounds["theta_lower"],
        "theta_upper": bounds["theta_upper"],
        "bounds_terminal_lower_score": bounds["terminal_lower_score"],
        "bounds_terminal_upper_score": bounds["terminal_upper_score"],
        "clustering_method": np.asarray(clustering_method),
        "clustering_info_json": np.asarray(json.dumps(clustering.info, default=str)),
        "metadata_json": np.asarray(json.dumps(jsonable_metadata(sample))),
    }
    arrays.update(world_boundaries)

    for key in ("part_id", "twists", "theta_min", "theta_max", "theta"):
        if key in sample:
            arrays[f"gt_{key}"] = to_numpy(sample[key])
    return arrays


def save_prediction(path: str | Path, arrays: dict[str, np.ndarray]) -> None:
    """Write prediction arrays to a compressed `.npz` archive."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)


def split_batch(batch: dict[str, Any]) -> list[dict[str, Any]]:
    """Un-collate a batch dict into per-sample dicts."""
    return [
        {
            key: value[idx] if isinstance(value, (torch.Tensor, list)) else value
            for key, value in batch.items()
        }
        for idx in range(batch["pc"].shape[0])
    ]


def build_dataset(cfg: Any, split: str, index: int | None = None):
    """Build `cfg.dataset` under the deterministic benchmark cloud seed."""
    cfg.seed = int(os.environ.get("EVAL_CLOUD_SEED", DEFAULT_CLOUD_SEED))
    dataset = factory.build_dataset(cfg, is_train=(split == "train"))
    return Subset(dataset, [index]) if index is not None else dataset


def infer(args: argparse.Namespace) -> None:
    """Load checkpoint and run inference on either `--input` or a configured dataset split."""
    _validate_args(args)
    device = torch.device(args.device)
    model, cfg = load_model(
        args.ckpt, args.config_file, None, device, overrides=args.opts
    )
    output_dir = Path(args.output_dir)

    if args.input is not None:
        sample = load_cloud_sample(args.input)
        pred = predict_sample(
            model,
            sample,
            n_clusters=int(args.num_clusters),
            clustering_method=args.clustering_method,
            bounds_step=args.bounds_step,
            bounds_max_steps=args.bounds_max_steps,
            device=device,
            root_strategy=args.root_strategy,
            postprocess=not args.no_postprocess,
        )
        save_prediction(output_dir / f"{sample['uid']}.npz", pred)
        return

    dataset = build_dataset(cfg, args.split, args.index)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size or 1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_samples,
    )

    for batch_idx, batch in enumerate(loader):
        if args.max_batches is not None and batch_idx >= args.max_batches:
            break
        batch_predictions: dict[str, np.ndarray] = {}
        for sample_idx, sample in enumerate(split_batch(batch)):
            pred = predict_sample(
                model,
                sample,
                n_clusters=resolve_num_clusters(args.num_clusters, sample),
                clustering_method=args.clustering_method,
                bounds_step=args.bounds_step,
                bounds_max_steps=args.bounds_max_steps,
                device=device,
                root_strategy=args.root_strategy,
                postprocess=not args.no_postprocess,
            )
            uid = str(sample.get("uid", f"sample_{batch_idx}_{sample_idx}"))
            if args.single_npz:
                for key, value in pred.items():
                    batch_predictions[f"{sample_idx}_{key}"] = value
            else:
                save_prediction(output_dir / f"{uid}.npz", pred)
        if args.single_npz:
            save_prediction(
                output_dir / f"batch_{batch_idx:06d}.npz", batch_predictions
            )


def main() -> None:
    infer(parse_args())


if __name__ == "__main__":
    main()
