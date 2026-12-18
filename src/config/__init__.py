"""Hydra configuration entry points shared by training, inference, and evaluation."""

from __future__ import annotations

import argparse
import os.path as osp
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf

from src.config.validation import validate_model_config, validate_training_config

__all__ = [
    "compose_config",
    "default_argument_parser",
    "setup",
    "validate_model_config",
    "validate_training_config",
]


def default_argument_parser(
    add_help: bool = True, default_config_file: str = ""
) -> argparse.ArgumentParser:
    """Build an argument parser with `--config-file` and trailing Hydra overrides."""
    parser = argparse.ArgumentParser(add_help=add_help)
    parser.add_argument(
        "--config-file",
        "-c",
        default=default_config_file,
        metavar="FILE",
        help="Path to a Hydra YAML config under configs/ (e.g., configs/config.yaml).",
    )
    parser.add_argument(
        "opts",
        help="Hydra overrides (e.g., dataset.train_batch_size=4 lr=1e-4).",
        default=None,
        nargs=argparse.REMAINDER,
    )
    return parser


def compose_config(
    config_file: str | Path,
    overrides: Sequence[str] = (),
    freeze: bool = True,
) -> DictConfig:
    """Compose a Hydra config with overrides and stamp a timestamped `output_dir`."""
    config_path = Path(config_file).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(config_path.parent)):
        cfg = compose(config_name=config_path.stem, overrides=list(overrides or []))
    stamp = datetime.now().astimezone().strftime("%y%m%d-%H%M%S")
    cfg.output_dir = osp.join(cfg.output_dir, cfg.name, stamp)
    if freeze:
        OmegaConf.set_readonly(cfg, True)
    return cfg


def setup(args: argparse.Namespace, freeze: bool = True) -> DictConfig:
    """Compose configuration from parsed CLI arguments."""
    return compose_config(args.config_file, args.opts, freeze=freeze)
