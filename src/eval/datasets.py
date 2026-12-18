"""Benchmark dataset registry fixing Hydra group, split, pose, and deterministic cloud seed."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from src.joints import DEFAULT_CLOUD_SEED

CLOUD_SEED: int = int(os.environ.get("EVAL_CLOUD_SEED", DEFAULT_CLOUD_SEED))


@dataclass(frozen=True)
class EvalDataset:
    """Specification of a benchmark dataset under a fixed split and evaluation pose."""

    name: str
    group: str  # configs/dataset/<group>.yaml
    split: str  # "train" | "val"
    pose: str  # "zero" | "random" | "max" | "min"
    note: str


DATASETS: dict[str, EvalDataset] = {
    "partnet_test": EvalDataset(
        "partnet_test",
        "partnet_test",
        "val",
        "zero",
        "PartNet-Mobility 77 test objects at rest",
    ),
    "partnet_test_random": EvalDataset(
        "partnet_test_random",
        "partnet_test",
        "val",
        "random",
        "PartNet-Mobility 77 test objects at random poses",
    ),
    "lightwheel": EvalDataset(
        "lightwheel",
        "lightwheel",
        "val",
        "zero",
        "Lightwheel 243 evaluation assets at rest",
    ),
    "lightwheel_random": EvalDataset(
        "lightwheel_random",
        "lightwheel",
        "val",
        "random",
        "Lightwheel 243 evaluation assets at random poses",
    ),
    "acd_test_random": EvalDataset(
        "acd_test_random",
        "acd_test",
        "val",
        "random",
        "ACD 135 test objects at random poses",
    ),
}


def spec(name: str) -> EvalDataset:
    """Return a registered `EvalDataset`, or a default val/rest spec for a Hydra dataset group."""
    return DATASETS.get(name) or EvalDataset(
        name, name, "val", "zero", "unregistered group, val split, rest pose"
    )


def build(ds: EvalDataset, cfg: Any):
    """Instantiate the dataset for `ds` with meshes, normals, and fixed `CLOUD_SEED`."""
    from src.data.loaders.factory import build_dataset

    cfg.seed = CLOUD_SEED
    cfg.dataset.eval_pose = ds.pose
    cfg.dataset.return_mesh = True
    cfg.dataset.return_normals = True
    return build_dataset(cfg, is_train=ds.split == "train")
