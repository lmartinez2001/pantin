#!/usr/bin/env python3
"""Strip optimizer state and internal metadata from a Lightning checkpoint for public release.

Keeps only `state_dict` (CPU tensors) and a sanitized `hyper_parameters.cfg` so `load_model()`
and `train.py ckpt_path=...` load the checkpoint identically at ~1/3 the file size.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf


def _sanitize_cfg(raw_cfg: Any, release_name: str) -> dict[str, Any]:
    """Convert saved cfg to plain Python dict and scrub local/internal paths."""
    cfg = (
        OmegaConf.to_container(raw_cfg, resolve=True)
        if OmegaConf.is_config(raw_cfg)
        else dict(raw_cfg)
    )
    cfg["name"] = release_name
    cfg["output_dir"] = "./exp_results"
    cfg["ckpt_path"] = ""
    cfg["partfield_init"] = ""
    cfg["continue_training"] = False
    return cfg


def export_checkpoint(src: Path, dst: Path, release_name: str) -> dict[str, Any]:
    """Export a clean weights-only checkpoint from `src` to `dst` and return summary info."""
    if not src.is_file():
        raise FileNotFoundError(f"Source checkpoint not found: {src}")
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    if "state_dict" not in ckpt:
        raise ValueError(f"{src}: missing 'state_dict'")
    if "hyper_parameters" not in ckpt or "cfg" not in ckpt["hyper_parameters"]:
        raise ValueError(f"{src}: missing 'hyper_parameters.cfg'")

    clean_sd = {k: v.detach().cpu() for k, v in ckpt["state_dict"].items()}
    clean_cfg = _sanitize_cfg(ckpt["hyper_parameters"]["cfg"], release_name)
    out = {
        "state_dict": clean_sd,
        "hyper_parameters": {"cfg": clean_cfg},
        "epoch": int(ckpt.get("epoch", 0)),
        "global_step": int(ckpt.get("global_step", 0)),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)
    return {
        "src": str(src),
        "dst": str(dst),
        "n_tensors": len(clean_sd),
        "src_mb": src.stat().st_size / (1024 * 1024),
        "dst_mb": dst.stat().st_size / (1024 * 1024),
        "epoch": out["epoch"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, help="Input Lightning .ckpt path.")
    parser.add_argument("--dst", required=True, help="Output release .ckpt path.")
    parser.add_argument(
        "--name", required=True, help="Public model name to record in cfg.name."
    )
    args = parser.parse_args()
    info = export_checkpoint(Path(args.src), Path(args.dst), args.name)
    print(
        f"exported {info['n_tensors']} tensors (epoch {info['epoch']}): "
        f"{info['src_mb']:.1f} MB -> {info['dst_mb']:.1f} MB ({info['dst']})"
    )


if __name__ == "__main__":
    main()
