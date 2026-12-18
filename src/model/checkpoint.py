"""Checkpoint state-dict migrations, PartField initialization, and resume state remapping."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from lightning.pytorch.utilities import rank_zero_info
from omegaconf import OmegaConf

from src.model.schedule import TRUNK_GROUPS

# Leading plane channels PartField reserved for its SDF decoder.
SDF_CHANNELS: int = 64

# (state_dict key, channel dimension) for tensors whose outputs emit triplane channels.
_PLANE_OUTPUT_KEYS: tuple[tuple[str, int], ...] = (
    ("triplane_transformer.upsampler.weight", 1),
    ("triplane_transformer.upsampler.bias", 0),
    ("triplane_transformer.mlp.2.weight", 0),
    ("triplane_transformer.mlp.2.bias", 0),
)

# Transformer input projections widened when the normals branch planes are concatenated.
_PARTFIELD_PAD_KEYS: tuple[str, ...] = (
    "triplane_transformer.downsampler.0.weight",
    "triplane_transformer.mlp.0.weight",
)


def strip_sdf_channels(state_dict: dict[str, Any], plane_channels: int) -> bool:
    """Drop the 64 legacy SDF plane channels in place if present; return whether modified."""
    up = state_dict.get("triplane_transformer.upsampler.weight")
    if up is None or up.shape[1] != plane_channels + SDF_CHANNELS:
        return False
    for key, dim in _PLANE_OUTPUT_KEYS:
        if key in state_dict:
            tensor = state_dict[key]
            state_dict[key] = tensor.narrow(
                dim, SDF_CHANNELS, tensor.shape[dim] - SDF_CHANNELS
            ).clone()
    return True


def merge_feature_norm(state_dict: dict[str, Any]) -> None:
    """Migrate standalone `feature_norm.*` weights into `feature_head.0.*` in place."""
    if "feature_norm.weight" not in state_dict:
        return
    for key in sorted(
        (k for k in state_dict if k.startswith("feature_head.")), reverse=True
    ):
        idx, rest = key.split(".", 2)[1:]
        state_dict[f"feature_head.{int(idx) + 1}.{rest}"] = state_dict.pop(key)
    for param in ("weight", "bias"):
        state_dict[f"feature_head.0.{param}"] = state_dict.pop(f"feature_norm.{param}")


def cfg_for_checkpoint(cfg: Any, state_dict: dict[str, Any]) -> Any:
    """Align `cfg.triplane_channels_high` with `state_dict` and disable `partfield_init`."""
    OmegaConf.set_struct(cfg, False)
    OmegaConf.set_readonly(cfg, False)
    cfg.partfield_init = ""
    head = state_dict.get("twist_head.0.weight")
    if head is not None:
        cfg.triplane_channels_high = int(head.shape[1])
    return cfg


def load_partfield_weights(model: Any, path: str | Path) -> None:
    """Initialize `pvcnn` and `triplane_transformer` from a PartField checkpoint."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"PartField checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    source = dict(ckpt.get("state_dict", ckpt))
    own = model.state_dict()
    new_sd: dict[str, torch.Tensor] = {}
    exact = 0
    padded = 0
    stripped = strip_sdf_channels(source, model.cfg.triplane_channels_high)

    for key, value in source.items():
        if not key.startswith(("pvcnn.", "triplane_transformer.")):
            continue
        if key not in own:
            if key.startswith("pvcnn.pc_encoder.encoder."):
                continue  # Unused higher PVCNN blocks from PartField.
            raise ValueError(f"partfield_init: checkpoint key {key} not in model")
        if own[key].shape == value.shape:
            new_sd[key] = value
            exact += 1
        elif (
            key in _PARTFIELD_PAD_KEYS
            and own[key].shape[0] == value.shape[0]
            and own[key].shape[2:] == value.shape[2:]
            and own[key].shape[1] > value.shape[1]
        ):
            pad = torch.zeros_like(own[key])
            pad[:, : value.shape[1]] = value
            new_sd[key] = pad
            padded += 1
        else:
            raise ValueError(
                f"partfield_init: shape mismatch at {key}: "
                f"model {tuple(own[key].shape)} vs ckpt {tuple(value.shape)}"
            )

    uncovered = [
        k
        for k in own
        if k.startswith(("pvcnn.", "triplane_transformer.")) and k not in new_sd
    ]
    if uncovered:
        raise ValueError(
            f"partfield_init: {len(uncovered)} model keys not covered, e.g. {uncovered[:5]}"
        )
    model.load_state_dict(new_sd, strict=False)
    suffix = ", SDF channels stripped" if stripped else ""
    print(
        f"partfield_init: loaded {exact + padded} tensors from {ckpt_path} "
        f"({exact} exact, {padded} zero-padded{suffix})",
        flush=True,
    )


def remap_optimizer_state(model: Any, checkpoint: dict[str, Any]) -> None:
    """Rebuild `optimizer_states` and `lr_schedulers` to match `model.param_groups()`."""
    sd = checkpoint["state_dict"]
    saved: dict[str, Any] = {}
    hyper: dict[str, Any] = {}
    for opt in checkpoint["optimizer_states"]:
        for group in opt["param_groups"]:
            names = [k for k in sd if k.startswith(group["name"] + ".")]
            if len(names) != len(group["params"]):
                raise ValueError(
                    f"{group['name']}: {len(names)} state_dict tensors for {len(group['params'])} params"
                )
            for idx_saved, name in zip(group["params"], names, strict=True):
                saved[name] = opt["state"].get(idx_saved)
        hyper = {
            k: v
            for k, v in opt["param_groups"][0].items()
            if k not in ("params", "name")
        }

    state: dict[int, Any] = {}
    param_groups: list[dict[str, Any]] = []
    idx = 0
    for name, params in model.param_groups():
        names = [param_name for param_name, _ in params]
        for param_name in names:
            if saved.get(param_name) is not None:
                state[idx] = saved[param_name]
            idx += 1
        param_groups.append(
            hyper | {"params": list(range(idx - len(names), idx)), "name": name}
        )

    checkpoint["optimizer_states"] = [{"state": state, "param_groups": param_groups}]
    sched = checkpoint["lr_schedulers"][0]
    for key in ("base_lrs", "_last_lr", "lr_lambdas"):
        if isinstance(sched.get(key), list):
            sched[key] = [sched[key][0]] * len(param_groups)
    checkpoint["lr_schedulers"] = [sched]

    own = set(dict(model.named_parameters())) | set(dict(model.named_buffers()))
    dropped = [k for k in sd if k not in own]
    for key in dropped:
        del sd[key]
    rank_zero_info(
        f"resume: optimizer state remapped onto {len(param_groups)} groups "
        f"({len(state)} tensors carried, {len(dropped)} unused keys dropped)"
    )


def impose_resume_hyperparameters(model: Any, checkpoint: dict[str, Any]) -> None:
    """Rescale restored optimizer/scheduler learning rates and weight decay to match `model.cfg`."""
    cfg = model.cfg
    sched = checkpoint["lr_schedulers"][0]
    groups = checkpoint["optimizer_states"][0]["param_groups"]
    head_idx = next(
        (i for i, g in enumerate(groups) if g["name"] not in (*TRUNK_GROUPS, "lora")),
        0,
    )
    scale = cfg.lr / sched["base_lrs"][head_idx]
    for group in groups:
        group["lr"] *= scale
        group["initial_lr"] *= scale
        group["weight_decay"] = cfg.weight_decay
    sched["base_lrs"] = [b * scale for b in sched["base_lrs"]]
    sched["_last_lr"] = [lr * scale for lr in sched["_last_lr"]]
    if scale != 1.0:
        rank_zero_info(
            f"resume: lr rescaled by {scale:g} to cfg.lr={cfg.lr:g}, weight_decay={cfg.weight_decay:g}"
        )
