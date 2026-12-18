"""Multi-GPU parallel evaluation runner writing per-object JSONL rows and summaries."""

from __future__ import annotations

import datetime
import json
import os
import queue
import time
from collections.abc import Sequence

import numpy as np

from src.eval import datasets as D
from src.eval.metrics import METRICS, Protocol, Record, joints, limits, score
from src.eval.model import perturb, subsample
from src.eval.readouts import Readout, run_readout
from src.eval.summary import joint_block, read_rows, summarize
from src.eval.tree import tree_row
from src.inference.bounds import part_limits_head, part_roots
from src.inference.clustering.base import densify_labels
from src.model.inference import (
    checkpoint_identity,
    compose_cfg,
    encode,
    git_commit,
    load_model,
)

__all__ = ["evaluate", "joint_block", "read_rows", "summarize"]


def _worker(
    gpu,
    threads,
    ckpt,
    config,
    dataset_names,
    readouts,
    protocol,
    metric_names,
    method_kwargs,
    stage_kwargs,
    tree_ckpt,
    final_only,
    tasks,
    results,
) -> None:
    import torch

    torch.set_num_threads(threads)
    device = torch.device(f"cuda:{gpu}" if gpu >= 0 else "cpu")
    if gpu >= 0:
        torch.cuda.set_device(device)

    model, cfg = load_model(ckpt, config, D.spec(dataset_names[0]).group, device)
    barrier = protocol.art_ranges == "barrier"
    if barrier and protocol.range_source == "head" and model.limit_head is None:
        raise ValueError(
            "--range-source head needs a checkpoint with a limit head (loss.use_limit_head)"
        )
    if barrier and model.barrier_head is None:
        raise ValueError(
            "--art-ranges barrier needs a checkpoint with a barrier head (loss.use_barrier)"
        )
    tree_model = (
        load_model(tree_ckpt, config, D.spec(dataset_names[0]).group, device)[0]
        if tree_ckpt
        else None
    )

    sets = {}
    for name in dataset_names:
        ds = D.spec(name)
        c = cfg.copy()
        c.dataset = compose_cfg(ds.group, config).dataset
        sets[name] = D.build(ds, c)

    while True:
        task = tasks.get()
        if task is None:
            return
        name, index = task
        t_obj = time.perf_counter()
        sample = subsample(sets[name][index], protocol.points, protocol.seed + index)
        if protocol.noise > 0 or protocol.view > 0:
            sample = perturb(
                sample,
                protocol.noise,
                protocol.view,
                protocol.seed + index,
                protocol.n_views,
                protocol.noise_normals,
                protocol.normal_k,
            )
        gt = sample["part_id"].numpy()
        gt_k = int(np.unique(gt).size)
        if gt_k < 2 and (protocol.view > 0 or 0 < protocol.points < 100000):
            results.put(
                (
                    name,
                    index,
                    sample["uid"],
                    [
                        {
                            "uid": sample["uid"],
                            "dataset": name,
                            "method": "one_part_seen",
                            "index": index,
                            "n_points": int(gt.size),
                        }
                    ],
                    time.perf_counter() - t_obj,
                )
            )
            continue
        if gt_k < 2:
            raise ValueError(
                f"{name}[{index}] {sample['uid']}: {gt_k} GT part in the scored cloud"
            )

        n_clusters = gt_k if protocol.k == "metadata" else int(protocol.k)
        pc = sample["pc"].to(device)
        t0 = time.perf_counter()
        enc = encode(model, pc[None], sample["normals"].to(device)[None])
        features = enc["point_features"][0].float().contiguous().cpu().numpy()
        twists = enc["twists"][0].float().cpu().numpy()
        encode_s = time.perf_counter() - t0
        gt_state = {
            k: sample[k].numpy() if k in sample else None
            for k in ("theta_min", "theta", "joint_scale")
        }
        ctx = {
            "points": sample["pc"].numpy(),
            "features": features,
            "twists": twists,
            "n_clusters": n_clusters,
            "gt": gt,
            "normals": sample["normals"].numpy(),
            "mesh_vertices": sample["mesh_vertices"].numpy(),
            "mesh_faces": sample["mesh_faces"].numpy(),
            "face_indices": sample["point_face_index"].numpy(),
        }
        rows, cache = [], {}

        def record(stage_name, labels, info, seconds):
            labels = np.asarray(labels, dtype=np.int64)
            roots = None
            if barrier:
                dense, _ = densify_labels(labels)
                if protocol.range_source == "head":
                    roots = part_limits_head(
                        model.limit_head,
                        enc["embeddings"][0],
                        enc["twists"][0],
                        dense,
                        int(dense.max()) + 1,
                    )
                else:
                    roots = part_roots(
                        model.barrier_head,
                        model.transport,
                        enc["embeddings"][0],
                        enc["twists"][0],
                        dense,
                        int(dense.max()) + 1,
                        protocol.bounds_step,
                        protocol.bounds_max_steps,
                        protocol.range_stat,
                        ctx["points"],
                        gt,
                        model.barrier_geo_head,
                        ctx["normals"],
                    )
            return Record(
                uid=sample["uid"],
                dataset=name,
                index=index,
                name=stage_name,
                points=ctx["points"],
                gt=gt,
                labels=labels,
                n_clusters=n_clusters,
                twists=twists,
                gt_twists=sample["twists"].numpy(),
                gt_class=sample["joint_class"].numpy(),
                gt_theta_max=sample["theta_max"].numpy(),
                info=info,
                seconds=seconds,
                encode_s=encode_s,
                cache=cache,
                roots=roots,
                gt_theta_min=gt_state["theta_min"],
                gt_theta=gt_state["theta"],
                gt_joint_scale=gt_state["joint_scale"],
                normals=ctx["normals"],
            )

        for readout in readouts:
            for stage_name, labels, info, seconds in run_readout(
                readout, ctx, protocol.seed, method_kwargs, stage_kwargs
            ):
                if not final_only or stage_name == readout.names[-1]:
                    rows.append(
                        score(
                            record(stage_name, labels, info, seconds),
                            protocol,
                            metric_names,
                        )
                    )

        topology = {
            k: sample[k]
            for k in ("link_names", "parent_link", "link_part_ids", "root_link")
        }
        topology["kinematic_distance"] = sample["kinematic_distance"].numpy()
        tree_features = features
        if tree_model is not None:
            tree_features = (
                encode(tree_model, pc[None], sample["normals"].to(device)[None])[
                    "point_features"
                ][0]
                .float()
                .cpu()
                .numpy()
            )
        rows.append(
            {
                "uid": sample["uid"],
                "dataset": name,
                "method": "gt_tree",
                "index": index,
                "cloud_seed": D.CLOUD_SEED,
                **tree_row(ctx["points"], tree_features, twists, gt, topology),
            }
        )
        if barrier:
            rec = record("gt_parts", gt, {}, 0.0)
            rows.append(
                {
                    "uid": rec.uid,
                    "dataset": name,
                    "method": "gt_parts",
                    "index": index,
                    "cloud_seed": D.CLOUD_SEED,
                    **limits(rec, protocol),
                    **joints(rec, protocol),
                }
            )
        results.put((name, index, sample["uid"], rows, time.perf_counter() - t_obj))


def evaluate(
    ckpt: str,
    dataset_names: Sequence[str],
    readouts: Sequence[Readout],
    protocol: Protocol,
    out: str,
    gpus: Sequence[int] = (0,),
    workers_per_gpu: int = 4,
    threads: int = 4,
    config: str = "configs/config.yaml",
    max_objects: int = 0,
    metric_names: Sequence[str] | None = None,
    method_kwargs: dict | None = None,
    stage_kwargs: dict | None = None,
    tree_ckpt: str = "",
    mp_context: str = "spawn",
    final_only: bool = False,
    every: int = 1,
) -> str:
    """Evaluate a checkpoint across datasets/readouts in parallel; write JSONL and summary."""
    import torch
    import torch.multiprocessing as mp

    if not dataset_names:
        raise ValueError("dataset_names must be non-empty")
    if not gpus or workers_per_gpu < 1 or threads < 1 or every < 1:
        raise ValueError(
            f"Invalid worker config: gpus={gpus}, workers_per_gpu={workers_per_gpu}, "
            f"threads={threads}, every={every}"
        )
    if metric_names is not None:
        unknown_metrics = [m for m in metric_names if m not in METRICS]
        if unknown_metrics:
            raise ValueError(
                f"Unknown metrics {unknown_metrics}: expected subset of {sorted(METRICS)}"
            )

    off_rest = [n for n in dataset_names if D.spec(n).pose != "zero"]
    if protocol.articulated and off_rest:
        raise ValueError(
            f"{off_rest} are not at rest: score them with articulated=False (--no-articulated)"
        )

    stamp = {
        "commit": git_commit(),
        "checkpoint": checkpoint_identity(ckpt),
        "tree_checkpoint": checkpoint_identity(tree_ckpt) if tree_ckpt else None,
        "protocol": protocol.describe(),
        "readouts": [r.names[-1] for r in readouts],
        "datasets": list(dataset_names),
        "started": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "gpus": list(gpus),
        "workers_per_gpu": workers_per_gpu,
        "fp32": {
            "matmul_precision": torch.get_float32_matmul_precision(),
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        },
    }

    sizes = {}
    for name in dataset_names:
        ds = D.spec(name)
        n = len(D.build(ds, compose_cfg(ds.group, config)))
        sizes[name] = n if max_objects <= 0 else min(n, max_objects)
    all_tasks = [
        (name, i) for name in dataset_names for i in range(0, sizes[name], every)
    ]

    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    ctx = mp.get_context(mp_context)
    tasks, results = ctx.Queue(), ctx.Queue()
    for task in all_tasks:
        tasks.put(task)
    n_workers = len(gpus) * workers_per_gpu
    for _ in range(n_workers):
        tasks.put(None)

    workers = [
        ctx.Process(
            target=_worker,
            args=(
                gpu,
                threads,
                ckpt,
                config,
                list(dataset_names),
                list(readouts),
                protocol,
                metric_names,
                method_kwargs,
                stage_kwargs,
                tree_ckpt,
                final_only,
                tasks,
                results,
            ),
            daemon=True,
        )
        for gpu in gpus
        for _ in range(workers_per_gpu)
    ]
    for worker in workers:
        worker.start()
    size_summary = ", ".join(f"{k}={v}" for k, v in sizes.items())
    print(
        f"{n_workers} workers on gpus {list(gpus)}; {len(all_tasks)} objects ({size_summary})",
        flush=True,
    )

    t_start = time.perf_counter()
    with open(out, "w") as handle:
        handle.write(json.dumps({"stamp": stamp}) + "\n")
        for done in range(1, len(all_tasks) + 1):
            while True:
                try:
                    name, _index, uid, rows, seconds = results.get(timeout=30)
                    break
                except queue.Empty:
                    if any(
                        not w.is_alive() and w.exitcode not in (0, None)
                        for w in workers
                    ):
                        raise RuntimeError(
                            "Evaluation worker crashed; see traceback above"
                        ) from None
                    if not any(w.is_alive() for w in workers):
                        raise RuntimeError(
                            f"All workers exited with {len(all_tasks) - done + 1} objects unscored"
                        ) from None
            handle.writelines(json.dumps(row) + "\n" for row in rows)
            handle.flush()
            tag = "  ".join(
                f"{r['method']} g{r['giou']:+.3f}"
                + (f" art{r['giou_art']:+.3f}" if "giou_art" in r else "")
                for r in rows
                if "giou" in r
            )
            print(
                f"[{done}/{len(all_tasks)}] {name} {uid} {seconds:.1f}s  {tag}",
                flush=True,
            )
    for worker in workers:
        worker.join()
    print(f"done in {time.perf_counter() - t_start:.0f} s", flush=True)
    return summarize(out)
