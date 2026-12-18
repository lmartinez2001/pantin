"""Boundary validation for model and training configurations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.losses import TWIST_LOSSES

VAL_POSE_PREFIX: dict[str, str] = {
    "random": "val",
    "zero": "val_rest",
    "max": "val_high",
    "min": "val_min",
}


def val_pose_list(cfg: Any) -> list[str]:
    """Return `cfg.dataset.val_poses` as a normalized list of pose names."""
    poses = cfg.dataset.val_poses
    if isinstance(poses, str):
        poses = poses.split(",")
    cleaned = [str(p).strip("'\" ").lower() for p in poses or []]
    return [p for p in cleaned if p and p not in ("null", "none")]


def validate_model_config(cfg: Any) -> None:
    """Validate architecture and loss invariants before building `Model`."""
    loss_cfg = cfg.loss
    unknown_poses = [p for p in val_pose_list(cfg) if p not in VAL_POSE_PREFIX]
    if unknown_poses:
        raise ValueError(
            f"dataset.val_poses {unknown_poses}: expected subset of {tuple(VAL_POSE_PREFIX)}"
        )
    if loss_cfg.use_twist and loss_cfg.twist_loss_type not in TWIST_LOSSES:
        raise ValueError(
            f"loss.twist_loss_type={loss_cfg.twist_loss_type!r}: expected one of {TWIST_LOSSES}"
        )
    if loss_cfg.use_barrier and not loss_cfg.use_twist:
        raise ValueError("loss.use_barrier=true requires loss.use_twist=true")

    n_xpose = sum(
        int(cfg[k])
        for k in (
            "n_neg_xpose",
            "n_neg_xpose_hard_pc",
            "n_neg_xpose_feat_pc",
            "n_neg_xpose_adj_pc",
        )
    )
    if loss_cfg.use_cross_pose and n_xpose == 0:
        raise ValueError(
            "loss.use_cross_pose=true requires at least one cross-pose negative (n_neg_xpose* > 0)"
        )

    if loss_cfg.use_pose_code:
        dim = int(cfg.pose_code_dim)
        if dim <= 0 or dim % 2 != 0 or dim >= int(cfg.triplane_channels_high):
            raise ValueError(
                f"pose_code_dim={dim} must be positive, even, and < triplane_channels_high ({cfg.triplane_channels_high})"
            )

    expected_in = int(cfg.triplane_channels_low) * 2
    pvcnn_out = int(cfg.pvcnn.z_triplane_channels)
    if expected_in != pvcnn_out:
        raise ValueError(
            f"triplane_channels_low * 2 ({expected_in}) must match pvcnn.z_triplane_channels ({pvcnn_out})"
        )

    if int(cfg.lora_rank) < 0:
        raise ValueError(f"lora_rank must be >= 0, got {cfg.lora_rank}")
    if int(cfg.trunk_last_blocks) < 0:
        raise ValueError(f"trunk_last_blocks must be >= 0, got {cfg.trunk_last_blocks}")
    if int(cfg.lora_rank) > 0 and int(cfg.trunk_last_blocks) > 0:
        raise ValueError(
            "lora_rank > 0 and trunk_last_blocks > 0 are mutually exclusive"
        )
    if int(cfg.trunk_last_blocks) > 0 and cfg.trunk_lr == 0:
        raise ValueError(
            "trunk_last_blocks > 0 cannot be combined with trunk_lr=0 (frozen trunk)"
        )

    partfield_init = cfg.partfield_init
    if partfield_init and not Path(str(partfield_init)).exists():
        raise FileNotFoundError(
            f"partfield_init checkpoint not found: {partfield_init}"
        )


def validate_training_config(cfg: Any) -> None:
    """Validate all model, data, augmentation, and optimizer settings at the training boundary."""
    validate_model_config(cfg)

    if float(cfg.lr) <= 0:
        raise ValueError(f"lr must be > 0, got {cfg.lr}")
    if float(cfg.weight_decay) < 0:
        raise ValueError(f"weight_decay must be >= 0, got {cfg.weight_decay}")
    if int(cfg.training_epochs) <= 0:
        raise ValueError(f"training_epochs must be > 0, got {cfg.training_epochs}")
    if int(cfg.grad_accum_steps) < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {cfg.grad_accum_steps}")

    if cfg.use_normals_branch and not cfg.dataset.return_normals:
        raise ValueError("use_normals_branch=true requires dataset.return_normals=true")
    if cfg.loss.use_cross_pose and not (
        cfg.dataset.sample_pair and cfg.dataset.pair_correspondence
    ):
        raise ValueError(
            "loss.use_cross_pose=true requires dataset.sample_pair=true and dataset.pair_correspondence=true"
        )
    if cfg.augment.rot_z90 and cfg.augment.global_se3:
        raise ValueError(
            "augment.rot_z90 and augment.global_se3 are mutually exclusive"
        )
    if (
        cfg.augment.pair_rot_independent
        and cfg.augment.rot_z90
        and cfg.dataset.sample_pair
        and cfg.dataset.pair_correspondence
        and cfg.loss.use_barrier
    ):
        raise ValueError(
            "augment.pair_rot_independent cannot be enabled with loss.use_barrier=true"
        )
