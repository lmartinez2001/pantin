"""The whole training path on CPU with a tiny model: the composed config builds, configure_optimizers
covers every trainable parameter, one training step (recipe losses, the gradient-conflict probe, the
AdamW update-ratio log) and one validation step run and are finite."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from src.model.model_trainer import Model

B, N, L = 2, 2048, 4
TINY = [
    "partfield_init=''", "transformer_dim=64", "triplane_channels_low=16", "triplane_channels_high=48",
    "triplane_mlp_hidden=32", "pvcnn.z_triplane_channels=32", "pvcnn.unet_cfg.start_hidden_channels=32",
    "feature_dim=16", "twist_dim=16", "pose_code_dim=8", "n_neg_random=16", "n_neg_feat_pc=16",
    "n_neg_xpose=16", "dataset.n_art_anchor=64", "dataset.n_neg_pairs=64", "dataset.pc_num_pts=2048",
    "log_grad_conflict_every=1", "log_optim_every=1",
]  # fmt: skip


def build(overrides=()):
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(Path("configs").resolve())):  # fmt: skip
        cfg = compose(config_name="config", overrides=TINY + list(overrides))
    model = Model(cfg)
    model.trainer = SimpleNamespace(estimated_stepping_batches=100, max_epochs=10, is_global_zero=True, global_rank=0, global_step=0, fit_loop=SimpleNamespace(_should_accumulate=lambda: False))  # fmt: skip
    model.logged = {}
    model.log = lambda name, value, **kw: model.logged.__setitem__(name, value)
    model.log_dict = lambda d, **kw: model.logged.update(d)
    return model


def batch(seed=0):
    """A synthetic sample pair: L parts, part-constant screws, a corresponding pair."""
    g = torch.Generator().manual_seed(seed)
    pc = torch.rand(B, N, 3, generator=g) * 1.8 - 0.9
    part_id = torch.randint(0, L, (B, N), generator=g)
    twists = torch.randn(B, L, 6, generator=g)
    twists[:, 0] = 0
    joint_class = torch.tensor([0, 1, 2, 2]).expand(B, L)
    theta = torch.rand(B, L, 1, generator=g)
    idx = part_id.unsqueeze(-1)
    pick = lambda per_part: per_part.gather(1, idx.expand(-1, -1, per_part.shape[-1]))
    anchor = torch.randint(0, N, (B, 64), generator=g)
    return {
        "pc": pc,
        "normals": torch.nn.functional.normalize(
            torch.randn(B, N, 3, generator=g), dim=-1
        ),
        "part_id": part_id,
        "triplet_art_anchor_idx": anchor,
        "triplet_art_positive_idx": torch.randint(0, N, (B, 64, 1), generator=g),
        "triplet_art_negative_idx": torch.randint(0, N, (B, 64, 64), generator=g),
        "kinematic_distance": torch.tensor(
            [[0, 1, 1, 2], [1, 0, 2, 3], [1, 2, 0, 1], [2, 3, 1, 0]]
        )
        .float()
        .expand(B, L, L),  # fmt: skip
        "twists": pick(twists),
        "theta_min": pick(torch.zeros(B, L, 1)),
        "theta_max": pick(torch.ones(B, L, 1) * 1.5),
        "theta": pick(theta),
        "joint_scale": pick(
            torch.where(joint_class == 2, np.pi, 1.0).unsqueeze(-1).float()
        ),
        "joint_class": joint_class.gather(1, part_id),
        "pc_pair": pc + 0.01,
        "normals_pair": torch.nn.functional.normalize(
            torch.randn(B, N, 3, generator=g), dim=-1
        ),
        "part_id_pair": part_id,
        "theta_pair": pick(theta + 0.1),
    }


def test_optimizer_covers_every_trainable_parameter():
    model = build()
    (opt,), (sched,) = model.configure_optimizers()
    in_groups = {id(p) for g in opt.param_groups for p in g["params"]}
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert in_groups == trainable
    assert sched["interval"] == "step"
    assert {g["name"] for g in opt.param_groups} == {"pvcnn", "triplane_transformer", "twist_head", "normals_mlp"}  # fmt: skip


def test_recipe_builds_only_the_heads_its_losses_read():
    model = build()
    assert model.twist_head is not None and model.feature_head is None
    assert model.transport is None and model.barrier_head is None
    assert set(model.loss_weights) == {
        "triplet",
        "twist",
        "cross_pose",
        "pose_abs",
        "pose_rel",
    }
    assert model.ddp_kwargs() == {
        "find_unused_parameters": False,
        "static_graph": True,
        "gradient_as_bucket_view": True,
        "broadcast_buffers": False,
    }
    barrier = build(["loss.use_barrier=true", "augment.pair_rot_independent=false"])
    assert barrier.feature_head is not None and barrier.barrier_head is not None
    assert {"barrier_bnd", "barrier_int", "barrier_pooled"} <= set(barrier.loss_weights)


def test_training_and_validation_steps_are_finite():
    model = build()
    (opt,), _ = model.configure_optimizers()
    model.train()
    loss = model.training_step(batch(), 0)
    assert torch.isfinite(loss)
    logged = {k: v for k, v in model.logged.items() if k.startswith("train/")}
    assert {"train/loss_step", "train/loss_epoch", "train/loss_triplet", "train/loss_twist", "train/loss_cross_pose", "train/loss_pose_abs", "train/loss_pose_rel", "train/twist_mse", "train/pose_abs_cos"} <= set(logged)  # fmt: skip
    assert any(k.startswith("train/gradcos/") for k in logged), (
        "the conflict probe logged nothing"
    )
    loss.backward()
    opt.step()  # populates the AdamW state the update-ratio log reads
    opt.zero_grad()
    model.training_step(batch(1), 1).backward()
    model.trainer.global_step = 1
    model.on_before_optimizer_step(opt)
    for name in ("pvcnn", "triplane_transformer", "twist_head", "normals_mlp"):
        ratio = model.logged[f"train/optim/{name}/updratio"]
        assert torch.isfinite(ratio) and ratio > 0
    assert torch.isfinite(model.logged["train/optim/grad_global"])

    model.eval()
    model.validation_step(batch(2), 0)
    val = {k: v for k, v in model.logged.items() if k.startswith("val/")}
    assert {"val/loss", "val/loss_triplet", "val/loss_twist", "val/loss_pose_abs", "val/varignon_residual", "val/infonce_acc_closest"} <= set(val)  # fmt: skip
    assert "val/loss_cross_pose" not in val
    assert all(torch.isfinite(torch.as_tensor(v)) for v in val.values())


@pytest.mark.parametrize(
    "group", ["tiny", "particulate", "partnet_test", "lightwheel", "artiverse"]
)
def test_dataset_configs_compose(group):
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(Path("configs").resolve())):  # fmt: skip
        cfg = compose(config_name="config", overrides=[f"dataset={group}"])
    assert cfg.dataset.pc_num_pts == 100000 and cfg.dataset.return_normals
    assert "defaults" not in cfg.dataset


def test_resume_remaps_a_checkpoint_of_the_old_layout():
    """A checkpoint saved with two optimizers, the barrier heads and PVCNN blocks this model does not build
    resumes exactly: every shared parameter keeps its AdamW moments, the rest is dropped."""
    old = build(["loss.use_barrier=true", "augment.pair_rot_independent=false"])
    main_groups = [
        "twist_head",
        "feature_head",
        "transport",
        "pvcnn",
        "triplane_transformer",
        "normals_mlp",
    ]
    named = dict(old.named_parameters())
    # the old PVCNN had three more blocks: fake parameters keyed between block 0 and the UNet
    extra = {
        f"pvcnn.pc_encoder.encoder.{i}.w": torch.nn.Parameter(torch.randn(3))
        for i in (1, 2)
    }
    old_sd = {}
    for k, v in old.state_dict().items():
        old_sd[k] = v.clone()
        if (
            k
            == [
                n
                for n in old.state_dict()
                if n.startswith("pvcnn.pc_encoder.encoder.0.")
            ][-1]
        ):
            old_sd.update({k2: v2.detach().clone() for k2, v2 in extra.items()})
    all_params = named | extra

    def group(name):
        return [
            all_params[k]
            for k in old_sd
            if k.startswith(name + ".") and k in all_params
        ]

    main = AdamW(
        [{"params": group(g), "name": g} for g in main_groups],
        lr=1e-3,
        weight_decay=0.01,
    )
    barrier = AdamW(
        [{"params": group("barrier_head"), "name": "barrier_head"}], lr=1e-3
    )
    for p in all_params.values():
        p.grad = torch.randn_like(p)
    main.step()
    barrier.step()
    scheds = [LambdaLR(o, lambda s: 1.0) for o in (main, barrier)]
    ckpt = {
        "state_dict": old_sd,
        "optimizer_states": [main.state_dict(), barrier.state_dict()],
        "lr_schedulers": [s.state_dict() for s in scheds],
    }

    new = build()
    new.on_load_checkpoint(ckpt)
    new.load_state_dict(ckpt["state_dict"], strict=True)
    (opt,), (sched,) = new.configure_optimizers()
    opt.load_state_dict(ckpt["optimizer_states"][0])
    sched["scheduler"].load_state_dict(ckpt["lr_schedulers"][0])
    assert len(ckpt["optimizer_states"]) == 1 and len(ckpt["lr_schedulers"]) == 1
    # the moments of a shared parameter are the saved ones
    old_idx = {n: i for g in main.state_dict()["param_groups"] for n, i in zip([k for k in old_sd if k.startswith(g["name"] + ".")], g["params"])}  # fmt: skip
    for name in (
        "twist_head.0.weight",
        "triplane_transformer.pos_embed",
        "normals_mlp.1.weight",
        "pvcnn.pc_encoder.encoder.0.point_features.layers.0.weight",
    ):
        p = dict(new.named_parameters())[name]
        torch.testing.assert_close(
            opt.state[p]["exp_avg"],
            main.state_dict()["state"][old_idx[name]]["exp_avg"],
        )
    assert all(p in opt.state for g in opt.param_groups for p in g["params"]), (
        "a parameter resumed without state"
    )
    for key in (
        "feature_head.0.weight",
        "barrier_head.0.weight",
        "pvcnn.pc_encoder.encoder.1.w",
    ):
        assert key not in ckpt["state_dict"]


def test_val_pose_list_accepts_lists_strings_and_a_quoted_null():
    from omegaconf import OmegaConf

    from src.model.model_trainer import val_pose_list

    for value, expected in ((None, []), ("null", []), ("'null'", []), ("random,zero", ["random", "zero"]), (["random", "max"], ["random", "max"])):  # fmt: skip
        assert (
            val_pose_list(OmegaConf.create({"dataset": {"val_poses": value}}))
            == expected
        )


def test_neg_curriculum_counts_reach_the_loss():
    """At epoch 0 the negatives curriculum trains with its *_start counts, finite."""
    model = build(
        ["neg_curriculum_epochs=10", "n_neg_random_start=32", "n_neg_feat_pc_start=0"]
    )
    model.trainer.current_epoch = 0
    model.on_train_epoch_start()
    assert model.neg_counts == {
        "n_neg_random": 32,
        "n_neg_hard_pc": 0,
        "n_neg_feat_pc": 0,
        "n_neg_adj_pc": 0,
    }
    out = model.training_step(batch(), 0)
    assert torch.isfinite(out if torch.is_tensor(out) else out["loss"])
