"""Wandb run-id persistence: Model.on_save_checkpoint stamps the id into the
checkpoint, train.py peeks it back out and builds the logger with
`id=<run_id>, resume="allow"`; plus pick_resume_ckpt. CPU only, wandb.login stubbed.
"""

import os
import sys
import tempfile
from contextlib import contextmanager
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import train as train_mod
from src.model.model_trainer import Model


@contextmanager
def chdir(path):
    """Temporarily change the working directory."""
    prev = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def stamp(logger_version):
    """Run the unbound hook against a stub `self` carrying a fake logger."""
    stub = SimpleNamespace(logger=SimpleNamespace(version=logger_version))
    checkpoint = {"state_dict": {}}
    Model.on_save_checkpoint(stub, checkpoint)
    return checkpoint


def test_on_save_checkpoint_stamps_wandb_id():
    """A string logger version is written as wandb_run_id."""
    assert stamp("abc123")["wandb_run_id"] == "abc123"


def test_on_save_checkpoint_skips_non_wandb_versions():
    """None (non-zero DDP ranks), int (TensorBoard) and "" stamp nothing."""
    assert "wandb_run_id" not in stamp(None)
    assert "wandb_run_id" not in stamp(0)
    assert "wandb_run_id" not in stamp("")


def test_peek_wandb_run_id_roundtrip():
    """peek_wandb_run_id returns the stamped id only under the checkpoint's own run
    name; None for another name (a branch), legacy, missing or no path."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "last.ckpt")
        torch.save(
            {
                "state_dict": {"w": torch.zeros(2)},
                "hyper_parameters": {"cfg": {"name": "arm"}},
                "wandb_run_id": "run42",
            },
            path,
        )
        assert train_mod.peek_wandb_run_id(path, "arm") == "run42"
        assert train_mod.peek_wandb_run_id(path, "arm_branch") is None

        legacy = os.path.join(tmp, "legacy.ckpt")
        torch.save(
            {
                "state_dict": {"w": torch.zeros(2)},
                "hyper_parameters": {"cfg": {"name": "arm"}},
            },
            legacy,
        )
        assert train_mod.peek_wandb_run_id(legacy, "arm") is None

        assert (
            train_mod.peek_wandb_run_id(os.path.join(tmp, "nope.ckpt"), "arm") is None
        )
        assert train_mod.peek_wandb_run_id(None, "arm") is None


def make_cfg(output_dir, continue_training=True, ckpt_path=""):
    """The cfg fields pick_resume_ckpt reads."""
    return SimpleNamespace(
        output_dir=output_dir, continue_training=continue_training, ckpt_path=ckpt_path
    )


def test_pick_resume_ckpt_prefers_newest():
    """The newest exp_results/<name>/*/last.ckpt wins."""
    with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
        base = os.path.join(tmp, "exp_results", "run_x")
        os.makedirs(os.path.join(base, "260801-000000"))
        os.makedirs(os.path.join(base, "260802-000000"))
        older = os.path.join(base, "260801-000000", "last.ckpt")
        newer = os.path.join(base, "260802-000000", "last.ckpt")
        for p in (older, newer):
            with open(p, "wb"):
                pass
        cfg = make_cfg(os.path.join(base, "260803-000000"))
        assert os.path.realpath(train_mod.pick_resume_ckpt(cfg)) == os.path.realpath(
            newer
        )


def test_pick_resume_ckpt_finetune_is_not_a_resume():
    """With continue_training=False, ckpt_path is a hot start and no resume ckpt is picked."""
    with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
        cfg = make_cfg(
            os.path.join(tmp, "exp_results", "run_x", "260801-000000"),
            continue_training=False,
            ckpt_path="pretrained.ckpt",
        )
        assert train_mod.pick_resume_ckpt(cfg) is None


def test_pick_resume_ckpt_falls_back_to_cfg_ckpt_path_else_raises():
    """Without a run directory, ckpt_path is the resume target; with neither, a resume raises (no silent
    fresh run under a resume's name)."""
    import pytest

    with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
        cfg = make_cfg(
            os.path.join(tmp, "exp_results", "run_x", "260801-000000"),
            ckpt_path="pretrained.ckpt",
        )
        assert train_mod.pick_resume_ckpt(cfg) == "pretrained.ckpt"
        with pytest.raises(FileNotFoundError):
            train_mod.pick_resume_ckpt(make_cfg(cfg.output_dir))


def test_pick_resume_ckpt_follows_output_dir_not_cwd():
    """The run directories are looked up under cfg.output_dir's root, wherever the process runs."""
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as elsewhere, chdir(elsewhere):  # fmt: skip
        base = os.path.join(tmp, "runs", "run_x")
        os.makedirs(os.path.join(base, "260801-000000"))
        with open(os.path.join(base, "260801-000000", "last.ckpt"), "wb"):
            pass
        cfg = make_cfg(os.path.join(base, "260802-000000"))
        assert train_mod.pick_resume_ckpt(cfg) == os.path.join(
            base, "260801-000000", "last.ckpt"
        )


def test_shipped_default_is_hot_start():
    """continue_training ships False: ckpt_path alone is a weights-only hot start."""
    from omegaconf import OmegaConf

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = OmegaConf.load(os.path.join(root, "configs", "config.yaml"))
    assert cfg.continue_training is False


def test_build_logger_wires_resume_kwargs():
    """build_logger passes id + resume="allow" when given a run id and nothing otherwise."""
    import wandb

    real_login = wandb.login
    wandb.login = lambda *a, **k: True
    os.environ.setdefault(
        "WANDB_PROJECT", "unit_test"
    )  # the launcher sets it from .env
    try:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = SimpleNamespace(
                dataset=SimpleNamespace(data_type="articraft_urdf"),
                name="unit_test_run",
                output_dir=tmp,
            )
            resumed = train_mod.build_logger(cfg, wandb_id="run42")
            # version must return the id without initializing the experiment.
            assert resumed._experiment is None
            assert resumed.version == "run42"
            assert resumed._wandb_init.get("resume") == "allow"

            fresh = train_mod.build_logger(cfg)
            assert fresh.version is None
            assert fresh._wandb_init.get("id") is None
    finally:
        wandb.login = real_login


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as exc:
            failures += 1
            print(f"FAIL {t.__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
