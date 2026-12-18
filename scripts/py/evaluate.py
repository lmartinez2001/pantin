#!/usr/bin/env python3
"""Evaluate a Pantin checkpoint on benchmarks across readout stages and metrics in parallel.

Examples:
    uv run scripts/py/evaluate.py --model checkpoints/pantin_stage2.ckpt --art-ranges barrier
    uv run scripts/py/evaluate.py --model checkpoints/pantin_stage2.ckpt --datasets partnet_test --gpus 0,1
    uv run scripts/py/evaluate.py --summarize results/eval.jsonl
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path

from src.eval.metrics import METRICS, Protocol
from src.eval.readouts import DEFAULT_METHODS, DEFAULT_STACKS, parse_readouts
from src.inference.bounds import RANGE_STATS


def _parse_json_arg(raw: str, flag: str) -> dict:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{flag}: invalid JSON ({exc})") from exc
    if not isinstance(parsed, dict):
        raise TypeError(f"{flag}: expected a JSON object, got {type(parsed).__name__}")
    return parsed


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add = ap.add_argument
    add("--model", help="Run name (exp_results/<name>/*/last.ckpt) or a .ckpt path.")
    add(
        "--datasets",
        default="partnet_test,lightwheel",
        help="Comma list of benchmark dataset names (see src/eval/datasets.py).",
    )
    add(
        "--methods",
        default=",".join(DEFAULT_METHODS),
        help="Comma list of base clusterers or baselines.",
    )
    add(
        "--refine",
        default=",".join(DEFAULT_STACKS),
        help="Comma list of '+'-joined refinement stage stacks.",
    )
    add(
        "--metrics",
        default=",".join(METRICS),
        help="Comma list of metric names from src/eval/metrics.py.",
    )
    add(
        "--gpus",
        default="0",
        help="Comma list of visible GPU indices (-1 for CPU).",
    )
    add(
        "--workers-per-gpu",
        type=int,
        default=4,
        help="Worker processes per GPU (each loads the model once).",
    )
    add(
        "--threads",
        type=int,
        default=1,
        help="BLAS/OpenMP threads per worker process.",
    )
    add("--k", default="metadata", help="'metadata' (GT part count) or an integer.")
    add("--points", type=int, default=100000, help="Cloud size scored (0 = all).")
    add("--chamfer-points", type=int, default=4096)
    add("--seed", type=int, default=0)
    add(
        "--particulate",
        action="store_true",
        help="Score PC and hinge line distances in Particulate's unit-box frame.",
    )
    add("--no-articulated", action="store_true", help="Skip articulated metrics.")
    add(
        "--art-oracle",
        default="none",
        choices=["static", "none", "axis", "origin", "all"],
    )
    add(
        "--art-ranges",
        default="gt",
        choices=["gt", "barrier"],
        help="Extents for articulated scoring: 'gt' (oracle) or 'barrier' (predicted limits).",
    )
    add(
        "--bounds-step",
        type=float,
        default=0.02,
        help="Root-search grid step (flow units).",
    )
    add(
        "--bounds-max-steps",
        type=int,
        default=100,
        help="Root-search grid points per side.",
    )
    add(
        "--axis-snap",
        type=float,
        default=55.0,
        help="Snap axes within this angle (deg) to nearest world axis (0 disables).",
    )
    add("--hinge-select", action="store_true")
    on = argparse.BooleanOptionalAction
    add(
        "--one-static",
        action=on,
        default=True,
        help="Designate one static part; every other part moves.",
    )
    add(
        "--mount-normal",
        action=on,
        default=True,
        help="Infer axis of weak moving parts from surrounding surface normals.",
    )
    add(
        "--weak-still",
        action=on,
        default=True,
        help="Keep weak moving parts stationary in articulated metrics.",
    )
    add(
        "--slide-clamp",
        action=on,
        default=True,
        help="Cap prismatic travel at each part's extent along its axis.",
    )
    add(
        "--range-stat",
        default="mean",
        choices=RANGE_STATS,
        help="Per-part pooling statistic queried by the barrier.",
    )
    add(
        "--range-source",
        default="barrier",
        choices=("barrier", "head"),
        help="Limit source under --art-ranges barrier ('barrier' or 'head').",
    )
    add(
        "--noise",
        type=float,
        default=0.0,
        help="Gaussian coordinate noise std as fraction of bbox diagonal.",
    )
    add(
        "--view",
        type=int,
        default=0,
        help="Partial-view occlusion seed (> 0 keeps visible points only).",
    )
    add(
        "--n-views", type=int, default=1, help="Number of camera viewpoints for --view."
    )
    add(
        "--noise-normals",
        default="pca",
        choices=("pca", "keep"),
        help="Normal handling under --noise ('pca' re-estimates; 'keep' preserves).",
    )
    add(
        "--normal-k",
        type=int,
        default=64,
        help="kNN neighborhood size for PCA normals.",
    )
    add("--method-kwargs", default="{}", help="JSON {method: {kwarg: value}}.")
    add("--stage-kwargs", default="{}", help="JSON {stage: {kwarg: value}}.")
    add("--max-objects", type=int, default=0, help="Cap objects per dataset (0 = all).")
    add("--every", type=int, default=1, help="Evaluate every N-th object.")
    add(
        "--final-only",
        action="store_true",
        help="Score only the final stage of each stack.",
    )
    add(
        "--tree-model",
        default="",
        help="Optional run name or .ckpt supplying features for gt_tree.",
    )
    add("--config", default="configs/config.yaml")
    add(
        "--out",
        default="",
        help="Output JSONL path (default: research/results/raw/eval_<model>_<date>.jsonl).",
    )
    add(
        "--summarize",
        metavar="JSONL",
        help="Print and write the summary of an existing JSONL without running inference.",
    )
    a = ap.parse_args()

    if a.summarize:
        from src.eval.summary import summarize

        summarize(a.summarize)
        return
    if not a.model:
        ap.error("--model is required unless --summarize is given")

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(a.threads)

    from src.eval.runner import evaluate
    from src.model.inference import resolve_checkpoint

    ckpt = resolve_checkpoint(a.model)
    if not Path(ckpt).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    tree_ckpt = resolve_checkpoint(a.tree_model) if a.tree_model else ""
    if tree_ckpt and not Path(tree_ckpt).is_file():
        raise FileNotFoundError(f"Tree checkpoint not found: {tree_ckpt}")

    datasets = [d for d in a.datasets.split(",") if d]
    readouts = parse_readouts(
        [m for m in a.methods.split(",") if m],
        a.refine.split(","),
    )
    metric_names = [m for m in a.metrics.split(",") if m]
    method_kwargs = _parse_json_arg(a.method_kwargs, "--method-kwargs")
    stage_kwargs = _parse_json_arg(a.stage_kwargs, "--stage-kwargs")

    protocol = Protocol(
        k=a.k,
        seed=a.seed,
        points=a.points,
        chamfer_points=a.chamfer_points,
        particulate_frame=a.particulate,
        articulated=not a.no_articulated,
        art_oracle=a.art_oracle,
        art_ranges=a.art_ranges,
        bounds_step=a.bounds_step,
        bounds_max_steps=a.bounds_max_steps,
        axis_snap=a.axis_snap,
        hinge_select=a.hinge_select,
        one_static=a.one_static,
        mount_normal=a.mount_normal,
        weak_still=a.weak_still,
        slide_clamp=a.slide_clamp,
        range_stat=a.range_stat,
        range_source=a.range_source,
        noise=a.noise,
        view=a.view,
        n_views=a.n_views,
        noise_normals=a.noise_normals,
        normal_k=a.normal_k,
    )

    tag = (
        os.path.basename(a.model).replace(".ckpt", "")
        if a.model.endswith(".ckpt")
        else a.model
    )
    out = (
        a.out
        or f"research/results/raw/eval_{tag}_{datetime.datetime.now().astimezone():%y%m%d-%H%M}.jsonl"
    )
    evaluate(
        ckpt,
        datasets,
        readouts,
        protocol,
        out,
        gpus=[int(g) for g in a.gpus.split(",")],
        workers_per_gpu=a.workers_per_gpu,
        threads=a.threads,
        config=a.config,
        max_objects=a.max_objects,
        metric_names=metric_names,
        method_kwargs=method_kwargs,
        stage_kwargs=stage_kwargs,
        tree_ckpt=tree_ckpt,
        final_only=a.final_only,
        every=a.every,
    )


if __name__ == "__main__":
    main()
