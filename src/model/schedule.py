"""Training schedules, curricula, worker RNG seeding, and module-group constants."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import threadpoolctl
import torch

from src.config.validation import VAL_POSE_PREFIX, val_pose_list

# Module prefixes belonging to the geometry encoder trunk (checked during hot starts).
TRUNK_PREFIXES: tuple[str, ...] = ("pvcnn.", "triplane_transformer.", "normals_mlp.")

# Optimizer parameter groups that receive `trunk_lr` when configured.
TRUNK_GROUPS: tuple[str, ...] = (
    "pvcnn",
    "triplane_transformer",
    "normals_mlp",
    "twist_head",
)

NEG_KEYS: tuple[str, ...] = (
    "n_neg_random",
    "n_neg_hard_pc",
    "n_neg_feat_pc",
    "n_neg_adj_pc",
)

__all__ = [
    "NEG_KEYS",
    "TRUNK_GROUPS",
    "TRUNK_PREFIXES",
    "VAL_POSE_PREFIX",
    "dataloader_worker_init",
    "lr_schedule",
    "neg_counts",
    "ramp",
    "val_pose_list",
]


def dataloader_worker_init(worker_id: int, rank: int) -> None:
    """Pin each DataLoader worker to one thread and an independent NumPy RNG stream."""
    del worker_id
    torch.set_num_threads(1)
    threadpoolctl.threadpool_limits(1)
    dataset = torch.utils.data.get_worker_info().dataset
    for idx, member in enumerate(getattr(dataset, "datasets", [dataset])):
        member.rng = np.random.default_rng([torch.initial_seed(), rank, idx])


def ramp(start: float, end: float, epoch: int, epochs: int) -> float:
    """Linearly interpolate from `start` to `end` over `epochs` epochs (`epochs <= 0` returns `end`)."""
    return end if epochs <= 0 else start + (end - start) * min(1.0, epoch / epochs)


def neg_counts(cfg: Any, epoch: int) -> dict[str, int]:
    """Compute per-strategy negative counts at `epoch` under the negatives curriculum."""
    counts: dict[str, int] = {}
    for key in NEG_KEYS:
        start_val = cfg[key + "_start"]
        start = cfg[key] if start_val is None else start_val
        counts[key] = round(ramp(start, cfg[key], epoch, cfg.neg_curriculum_epochs))
    return counts


def lr_schedule(
    warmup_steps: int,
    total_steps: int,
    decay_steps: int,
    final_ratio: float,
) -> Callable[[int], float]:
    """Return a step-indexed multiplier with linear warmup, flat plateau, and cosine decay tail."""
    decay_start = total_steps - decay_steps

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        if decay_steps > 0 and step >= decay_start:
            t = min(1.0, (step - decay_start) / decay_steps)
            return final_ratio + (1.0 - final_ratio) * 0.5 * (
                1.0 + math.cos(math.pi * t)
            )
        return 1.0

    return factor
