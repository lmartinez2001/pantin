"""Checkpoint loading and deterministic triplane encoding shared by inference and evaluation."""

from __future__ import annotations

import glob
import hashlib
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

from src.config import compose_config
from src.model.checkpoint import (
    cfg_for_checkpoint,
    merge_feature_norm,
    strip_sdf_channels,
)
from src.model.model_utils import split_point_features
from src.model.PVCNN import triplane_sample
from src.model.PVCNN.pvconv import deterministic_scatter
from src.screw import origin_from_moment

__all__ = [
    "build_from_checkpoint",
    "checkpoint_cfg",
    "checkpoint_identity",
    "compose_cfg",
    "encode",
    "encode_batch",
    "encode_sample",
    "git_commit",
    "gt_part_count",
    "load_model",
    "load_partfield",
    "read_planes",
    "resolve_checkpoint",
    "sample_vertex_features",
    "split_point_features",
]


def resolve_checkpoint(name_or_path: str) -> str:
    """Resolve a `.ckpt` path directly or locate the newest `exp_results/<name>/*/last.ckpt`."""
    if name_or_path.endswith(".ckpt"):
        return name_or_path
    paths = sorted(
        glob.glob(os.path.join("exp_results", name_or_path, "*", "last.ckpt"))
    )
    if not paths:
        raise FileNotFoundError(
            f"No checkpoint found for {name_or_path!r} (expected a .ckpt file or exp_results/{name_or_path}/*/last.ckpt)"
        )
    return paths[-1]


def checkpoint_identity(path: str | Path) -> dict[str, Any]:
    """Return `{path, size, sha1_1mb}` fingerprinting a checkpoint file."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    with ckpt_path.open("rb") as handle:
        head = handle.read(1 << 20)
    return {
        "path": str(ckpt_path.resolve()),
        "size": ckpt_path.stat().st_size,
        "sha1_1mb": hashlib.sha1(head).hexdigest(),
    }


def git_commit() -> str:
    """Return the current git revision (`-dirty` when modified), or `'unknown'` outside git."""
    try:
        res = subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unknown"


def compose_cfg(
    dataset_group: str | None = None,
    config_path: str = "configs/config.yaml",
    overrides: Sequence[str] = (),
) -> DictConfig:
    """Compose a writable Hydra config with optional `dataset=<group>` and overrides."""
    opts = ([f"dataset={dataset_group}"] if dataset_group else []) + list(overrides)
    cfg = compose_config(config_path, opts, freeze=False)
    OmegaConf.set_struct(cfg, False)
    return cfg


def checkpoint_cfg(saved: dict[str, Any], base: DictConfig) -> DictConfig:
    """Merge a checkpoint's saved `hyper_parameters.cfg` over `base` defaults."""
    cfg = OmegaConf.merge(base, OmegaConf.create(saved))
    OmegaConf.set_struct(cfg, False)
    OmegaConf.set_readonly(cfg, False)
    # Checkpoints predating `use_pose_code` have no pose-code block to strip at readout.
    if "use_pose_code" not in saved["loss"]:
        cfg.loss.use_pose_code = False
    return cfg


def build_from_checkpoint(
    cfg: DictConfig, state: dict[str, Any], device: str | torch.device = "cpu"
) -> Any:
    """Instantiate `Model(cfg)` in eval mode on `device` from a migrated `state_dict`."""
    from src.model.model_trainer import Model

    cfg = cfg_for_checkpoint(cfg, state)
    strip_sdf_channels(state, cfg.triplane_channels_high)
    merge_feature_norm(state)
    model = Model(cfg)
    # Allow unexpected keys from legacy heads no longer built; every active parameter must load.
    missing, unexpected = model.load_state_dict(state, strict=False)
    dropped = sorted({".".join(k.split(".")[:2]) for k in unexpected})
    print(
        f"loaded {len(state) - len(unexpected)}/{len(state)} checkpoint tensors; unused: {dropped}",
        flush=True,
    )
    if missing:
        raise RuntimeError(
            f"Checkpoint is missing parameters required by the model: {missing}"
        )
    return model.to(device).eval()


def load_partfield(
    config_path: str = "configs/config.yaml",
    dataset_group: str | None = None,
    device: str | torch.device = "cpu",
    path: str = "thirdp/particulate/PartField/model/model_objaverse.ckpt",
) -> tuple[Any, DictConfig]:
    """Load the pretrained PartField trunk with randomly initialized heads and no pose code."""
    from src.model.model_trainer import Model

    cfg = compose_cfg(dataset_group, config_path)
    cfg.partfield_init = path
    cfg.loss.use_pose_code = False
    cfg.dataset.return_normals = True
    return Model(cfg).to(device).eval(), cfg


def load_model(
    ckpt_path: str | Path,
    config_path: str = "configs/config.yaml",
    dataset_group: str | None = None,
    device: str | torch.device = "cpu",
    overrides: Sequence[str] = (),
) -> tuple[Any, DictConfig]:
    """Load a Pantin checkpoint with its saved architecture and requested dataset overrides."""
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "state_dict" not in ckpt or "hyper_parameters" not in ckpt:
        raise ValueError(
            f"Invalid checkpoint format in {path}: expected 'state_dict' and 'hyper_parameters'"
        )
    base = compose_cfg(dataset_group, config_path, overrides)
    cfg = checkpoint_cfg(ckpt["hyper_parameters"]["cfg"], base)
    cfg.dataset = OmegaConf.merge(cfg.dataset, base.dataset)
    cfg.dataset.return_normals = True
    return build_from_checkpoint(cfg, ckpt["state_dict"], device), cfg


@torch.no_grad()
def encode(
    model: Any,
    pc: torch.Tensor,
    normals: torch.Tensor | None = None,
    query: torch.Tensor | None = None,
) -> dict[str, torch.Tensor | None]:
    """Encode batched point clouds `(B, N, 3)` into triplanes and decode fields at `query`."""
    if pc.ndim != 3 or pc.shape[-1] != 3:
        raise ValueError(f"Expected pc shape (B, N, 3), got {tuple(pc.shape)}")
    if normals is not None and normals.shape != pc.shape:
        raise ValueError(
            f"Expected normals shape {tuple(pc.shape)}, got {tuple(normals.shape)}"
        )
    with deterministic_scatter(True):
        planes = model.encode_planes(pc, normals)  # (B, 3, C, R, R)
    return {
        "part_planes": planes,
        **read_planes(model, planes, pc if query is None else query),
    }


@torch.no_grad()
def read_planes(
    model: Any, planes: torch.Tensor, query: torch.Tensor
) -> dict[str, torch.Tensor | None]:
    """Sample triplanes `(B, 3, C, R, R)` at `query` `(B, M, 3)` and decode point fields."""
    feats = triplane_sample.sample_triplane_feat(planes, query)  # (B, M, C)
    # Flatten to 2-D before the Linear head so CPU and GPU matmul paths match closely.
    twists = model.twist_head(feats.flatten(0, 1)).view(
        *feats.shape[:-1], 6
    )  # (B, M, 6)
    if model.use_moment_twist:
        twists = origin_from_moment(twists, query)
    ident, pose_code = split_point_features(model.cfg, feats)
    return {
        "point_features": ident,
        "pose_code": pose_code,
        "embeddings": None if model.feature_head is None else model.feature_head(feats),
        "twists": twists,
    }


def encode_sample(
    model: Any,
    pc: torch.Tensor,
    normals: torch.Tensor | None = None,
    query: torch.Tensor | None = None,
) -> dict[str, torch.Tensor | None]:
    """Encode a single point cloud `(N, 3)` and return unbatched tensors."""
    if pc.ndim != 2 or pc.shape[-1] != 3:
        raise ValueError(f"Expected single pc shape (N, 3), got {tuple(pc.shape)}")
    out = encode(
        model,
        pc[None],
        None if normals is None else normals[None],
        None if query is None else query[None],
    )
    return {k: None if v is None else v[0] for k, v in out.items()}


def encode_batch(
    model: Any,
    pc: torch.Tensor,
    normals: torch.Tensor | None = None,
    chunk: int = 4,
) -> list[dict[str, torch.Tensor | None]]:
    """Encode `(P, N, 3)` point clouds in memory-bounded chunks and return a list of `P` dicts."""
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    out: list[dict[str, torch.Tensor | None]] = []
    for start in range(0, pc.shape[0], chunk):
        stop = min(start + chunk, pc.shape[0])
        enc = encode(
            model,
            pc[start:stop],
            None if normals is None else normals[start:stop],
        )
        out.extend(
            {k: None if v is None else v[i] for k, v in enc.items()}
            for i in range(stop - start)
        )
    return out


def sample_vertex_features(
    model: Any, part_planes: torch.Tensor, vertices: torch.Tensor
) -> dict[str, torch.Tensor | None]:
    """Decode single-sample triplanes `(3, C, R, R)` at mesh `vertices` `(V, 3)`."""
    out = read_planes(model, part_planes[None], vertices[None])
    return {k: None if v is None else v[0] for k, v in out.items()}


def gt_part_count(sample: dict[str, Any]) -> int:
    """Return the ground-truth part count `K` of a dataset sample."""
    return int(torch.unique(sample["part_id"]).numel())
