"""Release-contract tests: boundary validation, illegal-state rejection, checkpoint layout, and CLI fallbacks."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from lightning.pytorch.loggers import CSVLogger

from src.config.validation import validate_model_config, validate_training_config
from src.eval.metrics import Protocol
from src.model.inference import git_commit
from tests.test_model_cpu import TINY, build


def _compose(overrides=()):
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        version_base=None, config_dir=str(Path("configs").resolve())
    ):
        return compose(config_name="config", overrides=TINY + list(overrides))


def test_illegal_trunk_adaptation_combinations_rejected():
    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_model_config(_compose(["lora_rank=4", "trunk_last_blocks=1"]))
    with pytest.raises(ValueError, match="trunk_lr=0"):
        validate_model_config(_compose(["trunk_last_blocks=1", "trunk_lr=0"]))


def test_illegal_loss_and_data_combinations_rejected():
    with pytest.raises(ValueError, match="use_twist"):
        validate_model_config(
            _compose(["loss.use_barrier=true", "loss.use_twist=false"])
        )
    with pytest.raises(ValueError, match="return_normals"):
        validate_training_config(
            _compose(["use_normals_branch=true", "dataset.return_normals=false"])
        )
    with pytest.raises(ValueError, match="sample_pair"):
        validate_training_config(
            _compose(["loss.use_cross_pose=true", "dataset.sample_pair=false"])
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_training_config(
            _compose(["augment.rot_z90=true", "augment.global_se3=true"])
        )


def test_protocol_rejects_illegal_settings():
    with pytest.raises(ValueError):
        Protocol(art_oracle="bogus")
    with pytest.raises(ValueError):
        Protocol(art_ranges="bogus")
    with pytest.raises(ValueError):
        Protocol(k="0")
    with pytest.raises(ValueError):
        Protocol(bounds_step=-0.1)
    with pytest.raises(ValueError):
        Protocol(noise=-0.5)


def test_checkpoint_state_dict_keys_match_release_layout():
    """Verify released trunk + range top-level prefixes remain unchanged on `Model`."""
    stage1 = build()
    prefixes_s1 = {k.split(".")[0] for k in stage1.state_dict()}
    assert prefixes_s1 == {
        "logit_scale",
        "normals_mlp",
        "pvcnn",
        "triplane_transformer",
        "twist_head",
    }

    stage2 = build(["loss.use_barrier=true", "augment.pair_rot_independent=false"])
    prefixes_s2 = {k.split(".")[0] for k in stage2.state_dict()}
    assert prefixes_s2 == prefixes_s1 | {"feature_head", "transport", "barrier_head"}


def test_build_logger_falls_back_to_csv_without_wandb_project(monkeypatch, tmp_path):
    import train as train_mod

    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    cfg = SimpleNamespace(name="demo", output_dir=str(tmp_path))
    logger = train_mod.build_logger(cfg)
    assert isinstance(logger, CSVLogger)


def test_infer_has_no_eval_imports():
    """Ensure `infer.py` does not import from the evaluation package (`src.eval`)."""
    tree = ast.parse(Path("infer.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("src.eval"), (
                f"Layering violation: {node.module}"
            )
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("src.eval"), (
                    f"Layering violation: {alias.name}"
                )


def test_load_cloud_sample_npy_and_npz(tmp_path):
    import infer as infer_mod

    rng = np.random.default_rng(0)
    pts = rng.uniform(-2.0, 2.0, size=(256, 3)).astype(np.float32)
    npy_path = tmp_path / "chair.npy"
    np.save(npy_path, pts)
    sample = infer_mod.load_cloud_sample(npy_path)
    assert sample["pc"].shape == (256, 3)
    assert sample["normals"].shape == (256, 3)
    assert float(sample["pc"].abs().max()) <= 0.9 + 1e-4

    npz_path = tmp_path / "chair.npz"
    np.savez(npz_path, pc=pts)
    sample_npz = infer_mod.load_cloud_sample(npz_path)
    assert torch.allclose(sample_npz["pc"], sample["pc"])


def test_git_commit_fallback_outside_git(monkeypatch):
    import subprocess

    def _fail(*args, **kwargs):
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr(subprocess, "run", _fail)
    assert git_commit() == "unknown"


def test_export_release_ckpt_roundtrip(tmp_path):
    from omegaconf import OmegaConf

    from scripts.py.export_release_ckpt import export_checkpoint
    from src.model.inference import load_model

    model = build(["loss.use_barrier=true", "augment.pair_rot_independent=false"])
    raw_path = tmp_path / "raw.ckpt"
    out_path = tmp_path / "release.ckpt"
    saved_cfg = OmegaConf.to_container(model.cfg, resolve=True)
    saved_cfg["output_dir"] = "/tmp/internal/run"
    saved_cfg["ckpt_path"] = "/tmp/internal/trunk.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": {"cfg": saved_cfg},
            "optimizer_states": [{"fake": torch.zeros(1024)}],
            "wandb_run_id": "secret_id",
            "epoch": 30,
        },
        raw_path,
    )
    info = export_checkpoint(raw_path, out_path, "pantin_stage2_full")
    assert info["epoch"] == 30
    cleaned = torch.load(out_path, map_location="cpu", weights_only=False)
    assert "optimizer_states" not in cleaned and "wandb_run_id" not in cleaned
    assert cleaned["hyper_parameters"]["cfg"]["name"] == "pantin_stage2_full"
    assert cleaned["hyper_parameters"]["cfg"]["output_dir"] == "./exp_results"
    assert cleaned["hyper_parameters"]["cfg"]["ckpt_path"] == ""
    reloaded, _ = load_model(out_path, "configs/config.yaml", "tiny", "cpu")
    assert set(reloaded.state_dict()) == set(model.state_dict())
