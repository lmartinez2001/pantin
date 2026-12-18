"""Training entry point for Pantin (Stage 1 trunk and Stage 2 range fine-tuning)."""

from __future__ import annotations

import glob
import inspect
import os
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONWARNINGS", "ignore:pkg_resources is deprecated as an API")
warnings.filterwarnings("ignore", message="pkg_resources is deprecated as an API")

import torch
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint, TQDMProgressBar
from lightning.pytorch.loggers import CSVLogger, Logger, WandbLogger
from lightning.pytorch.strategies import DDPStrategy

from logging_utils import OutputCapture, is_main_process
from src.config import default_argument_parser, setup, validate_training_config
from src.model.schedule import TRUNK_PREFIXES


class EpochArchive(ModelCheckpoint):
    """Separate checkpoint callback for periodic `epoch=NN.ckpt` archives."""


def full_load(fn: Any) -> dict[str, Any]:
    """Pass `weights_only=False` when supported (Lightning >= 2.5 on Torch >= 2.6)."""
    return (
        {"weights_only": False}
        if "weights_only" in inspect.signature(fn).parameters
        else {}
    )


def has_ckpt_path(cfg: Any) -> bool:
    """Return True when `cfg.ckpt_path` specifies a checkpoint path."""
    return cfg.ckpt_path not in (None, "", "None")


def pick_resume_ckpt(cfg: Any) -> str | None:
    """Resolve the checkpoint for `trainer.fit(ckpt_path=...)` when `continue_training=true`."""
    if not cfg.continue_training:
        return None
    base = os.path.join(os.path.dirname(cfg.output_dir), "*")
    paths = sorted(
        glob.glob(os.path.join(base, "epoch=*.ckpt"))
        + glob.glob(os.path.join(base, "last.ckpt"))
    )
    if paths:
        return paths[-1]
    if has_ckpt_path(cfg):
        return cfg.ckpt_path
    raise FileNotFoundError(
        f"continue_training=true but no checkpoint under {base} and no ckpt_path"
    )


def peek_wandb_run_id(ckpt_path: str | None, name: str) -> str | None:
    """Return the W&B run ID stamped into `ckpt_path` if its saved run name matches `name`."""
    if not ckpt_path or not os.path.exists(ckpt_path):
        return None
    ckpt = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=False)
    saved = ckpt.get("hyper_parameters", {}).get("cfg")
    if saved is None or saved.get("name") != name:
        return None
    return ckpt.get("wandb_run_id")


def hot_start(cfg: Any):
    """Build `Model(cfg)` and load matching weights from `cfg.ckpt_path` (weights only, epoch 0)."""
    from src.model.checkpoint import strip_sdf_channels
    from src.model.lora import is_lora_key, remap_lora_keys
    from src.model.model_trainer import Model

    ckpt_path = Path(cfg.ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Hot-start checkpoint not found: {ckpt_path}")

    model = Model(cfg)
    saved = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=False)[
        "state_dict"
    ]
    strip_sdf_channels(saved, cfg.triplane_channels_high)
    remap_lora_keys(model, saved)
    own = model.state_dict()
    names = cfg.hot_start_skip
    skip = tuple(
        p.strip() + "."
        for p in (names.split(",") if isinstance(names, str) else names)
        if p.strip()
    )
    dropped = sorted(
        k
        for k in saved
        if k.startswith(skip) or (k in own and saved[k].shape != own[k].shape)
    )
    for key in dropped:
        del saved[key]
    result = model.load_state_dict(saved, strict=False)
    if is_main_process():
        print(
            f"hot start from {ckpt_path}: {len(own) - len(result.missing_keys)} tensors loaded, "
            f"{len(result.missing_keys)} missing, {len(result.unexpected_keys)} unexpected, "
            f"{len(dropped)} dropped (shape or hot_start_skip={skip})",
            flush=True,
        )
        for label, keys in (
            ("missing", result.missing_keys),
            ("unexpected", result.unexpected_keys),
            ("dropped", dropped),
        ):
            for key in list(keys)[:20]:
                print(f"  {label}: {key}", flush=True)
    missing_trunk = [
        k
        for k in result.missing_keys
        if k.startswith(TRUNK_PREFIXES) and not is_lora_key(k)
    ]
    if missing_trunk:
        raise RuntimeError(
            f"Hot start left {len(missing_trunk)} trunk tensors uninitialized "
            f"(first: {missing_trunk[0]}): verify the trunk architecture flags"
        )
    return model


def build_logger(cfg: Any, wandb_id: str | None = None) -> Logger:
    """Create a `WandbLogger` when `WANDB_PROJECT` is configured, else fall back to `CSVLogger`."""
    project = os.environ.get("WANDB_PROJECT", "").strip()
    disabled = os.environ.get("WANDB_MODE", "").lower() == "disabled"
    if not project or disabled:
        if is_main_process():
            reason = "WANDB_MODE=disabled" if disabled else "WANDB_PROJECT is unset"
            print(f"Using local CSVLogger ({reason}).", flush=True)
        return CSVLogger(save_dir=cfg.output_dir, name="metrics")

    import wandb

    wandb.login()
    resume_kwargs = {"id": wandb_id, "resume": "allow"} if wandb_id else {}
    return WandbLogger(
        project=project,
        name=cfg.name,
        save_dir=cfg.output_dir,
        log_model=False,
        **resume_kwargs,
    )


def train(cfg: Any) -> None:
    """Validate config, instantiate model and Lightning Trainer, and launch training."""
    validate_training_config(cfg)
    seed_everything(cfg.seed)
    torch.set_float32_matmul_precision("high" if cfg.tf32_matmul else "highest")

    with OutputCapture(os.path.join(cfg.output_dir, "training_output.log")):
        from src.model.model_trainer import Model

        if has_ckpt_path(cfg) and not cfg.continue_training:
            model = hot_start(cfg)
        else:
            model = Model(cfg)

        checkpoint_callbacks = [
            EpochArchive(
                dirpath=cfg.output_dir,
                filename="{epoch:02d}",
                save_top_k=-1,
                save_last=False,
                every_n_epochs=cfg.save_every_epoch,
                save_on_train_epoch_end=True,
                verbose=True,
            ),
            ModelCheckpoint(
                dirpath=cfg.output_dir,
                save_top_k=0,
                save_last=True,
                every_n_epochs=1,
                save_on_train_epoch_end=True,
            ),
        ]

        resume_ckpt = pick_resume_ckpt(cfg)
        wandb_id = peek_wandb_run_id(resume_ckpt, cfg.name)
        if wandb_id and is_main_process():
            print(f"resuming wandb run {wandb_id} from {resume_ckpt}")

        cuda = torch.cuda.is_available()
        devices = (
            (torch.cuda.device_count() if cuda else 1)
            if cfg.devices == "auto"
            else int(cfg.devices)
        )
        trainer = Trainer(
            devices=devices,
            accelerator="gpu" if cuda else "cpu",
            precision=cfg.precision,
            benchmark=cfg.cudnn_benchmark,
            strategy=DDPStrategy(**model.ddp_kwargs()) if devices > 1 else "auto",
            max_epochs=cfg.training_epochs,
            check_val_every_n_epoch=cfg.check_val_every_n_epoch,
            num_sanity_val_steps=0,
            log_every_n_steps=cfg.log_optim_every,
            limit_train_batches=cfg.limit_train_batches,
            accumulate_grad_batches=cfg.grad_accum_steps,
            use_distributed_sampler=False,
            gradient_clip_val=cfg.grad_clip_norm or None,
            profiler="simple",
            logger=build_logger(cfg, wandb_id),
            callbacks=checkpoint_callbacks
            + [TQDMProgressBar(refresh_rate=cfg.log_optim_every)],
        )

        if resume_ckpt is not None and is_main_process():
            print("loading latest ckpt: ", resume_ckpt)
        trainer.fit(model, ckpt_path=resume_ckpt, **full_load(trainer.fit))


def main() -> None:
    args = default_argument_parser().parse_args()
    train(setup(args))


if __name__ == "__main__":
    main()
