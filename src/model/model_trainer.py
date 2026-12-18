"""LightningModule for training the Pantin triplane trunk, twist head, and barrier range module."""

from __future__ import annotations

from functools import partial
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from src.config.validation import validate_model_config
from src.contact import N_FEATURES
from src.data.loaders.collate import collate_samples
from src.data.loaders.factory import build_dataset
from src.data.loaders.samplers import train_sampler, val_batches
from src.losses import (
    calc_barrier_loss,
    calc_barrier_loss_pooled,
    calc_cross_pose_infonce,
    calc_limit_regression_pooled,
    calc_pose_code_loss,
    calc_triplet_loss,
    calc_twist_loss,
    calc_varignon_residual,
    part_balance_weights,
)
from src.model.checkpoint import (
    impose_resume_hyperparameters,
    load_partfield_weights,
    remap_optimizer_state,
    strip_sdf_channels,
)
from src.model.latent_transport import FlowTransport
from src.model.lora import add_lora
from src.model.model_utils import Fp32Sequential, fourier_encode
from src.model.PVCNN.encoder_pc import TriPlanePC2Encoder
from src.model.PVCNN.triplane_sample import sample_triplane_feat
from src.model.schedule import (
    NEG_KEYS,
    TRUNK_GROUPS,
    VAL_POSE_PREFIX,
    dataloader_worker_init,
    lr_schedule,
    neg_counts,
    ramp,
    val_pose_list,
)
from src.model.train_stats import grad_conflict, optimizer_stats
from src.model.triplane import TriplaneTransformer
from src.screw import moment_at_points, origin_from_moment

__all__ = [
    "NEG_KEYS",
    "TRUNK_GROUPS",
    "VAL_POSE_PREFIX",
    "Model",
    "dataloader_worker_init",
    "head",
    "lr_schedule",
    "neg_counts",
    "ramp",
    "val_pose_list",
]


def head(in_dim: int, hidden: int, out_dim: int) -> Fp32Sequential:
    """Two-layer fp32 MLP head: `Linear -> ReLU -> Linear`."""
    return Fp32Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim)
    )


class Model(pl.LightningModule):
    """Pantin triplane trunk and active prediction heads.

    Submodule attribute names (`pvcnn`, `triplane_transformer`, `normals_mlp`,
    `twist_head`, `feature_head`, `transport`, `barrier_head`, `barrier_geo_head`,
    `limit_head`, `logit_scale`) match the released checkpoint state-dict layout.
    """

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.cfg = cfg
        validate_model_config(cfg)

        loss_cfg = cfg.loss
        channels = int(cfg.triplane_channels_high)
        self.use_barrier: bool = bool(loss_cfg.use_barrier)
        self.loss_weights: dict[str, float] = self._loss_weights(cfg)

        self.use_normals_branch: bool = bool(cfg.use_normals_branch)
        self.normals_mlp: nn.Module | None = None
        normals_branch_dim = 0
        if self.use_normals_branch:
            self.normals_fourier_bands = int(cfg.normals_fourier_bands)
            normals_embed_dim = 3 + 6 * self.normals_fourier_bands
            normals_branch_dim = int(cfg.normals_branch_dim)
            layers: list[nn.Module] = (
                [nn.LayerNorm(normals_embed_dim)] if cfg.normals_embed_norm else []
            )
            layers += [
                nn.Linear(normals_embed_dim, cfg.normals_mlp_hidden),
                nn.ReLU(),
                nn.Linear(cfg.normals_mlp_hidden, normals_branch_dim),
            ]
            self.normals_mlp = Fp32Sequential(*layers)

        self.triplane_transformer = TriplaneTransformer(
            input_dim=cfg.triplane_channels_low * 2 + normals_branch_dim,
            transformer_dim=cfg.transformer_dim,
            transformer_layers=6,
            transformer_heads=8,
            triplane_low_res=32,
            triplane_high_res=128,
            triplane_dim=channels,
            mlp_hidden=cfg.triplane_mlp_hidden,
        )
        self.pvcnn = TriPlanePC2Encoder(cfg.pvcnn, shape_min=-1, shape_length=2)

        # Build only the heads consumed by active loss terms so DDP has no unused parameters.
        self.twist_head = (
            head(channels, cfg.twist_dim, 6) if loss_cfg.use_twist else None
        )
        # Leading LayerNorm stabilizes the range head against high-norm trunk features.
        self.feature_head = (
            Fp32Sequential(
                nn.LayerNorm(channels),
                nn.Linear(channels, cfg.feature_dim),
                nn.ReLU(),
                nn.Linear(cfg.feature_dim, cfg.feature_dim),
            )
            if self.use_barrier
            else None
        )
        self.transport = (
            FlowTransport(**OmegaConf.to_container(cfg.latent_transport, resolve=True))
            if self.use_barrier
            else None
        )
        self.barrier_head = (
            head(cfg.feature_dim, cfg.twist_dim, 1) if self.use_barrier else None
        )
        self.barrier_geo_head: nn.Module | None = None
        if self.use_barrier and loss_cfg.barrier_geometry:
            self.barrier_geo_head = Fp32Sequential(
                nn.Linear(N_FEATURES + 1, 64),
                nn.SiLU(),
                nn.Linear(64, 64),
                nn.SiLU(),
                nn.Linear(64, 1),
            )
            nn.init.zeros_(self.barrier_geo_head[-1].weight)
            nn.init.zeros_(self.barrier_geo_head[-1].bias)
        self.limit_head: nn.Module | None = None
        if self.use_barrier and loss_cfg.use_limit_head:
            self.limit_head = Fp32Sequential(
                nn.Linear(cfg.feature_dim + 6, 256),
                nn.SiLU(),
                nn.Linear(256, 256),
                nn.SiLU(),
                nn.Linear(256, 2),
            )

        self.encode_points: int = int(cfg.encode_points)
        self.use_moment_twist: bool = bool(cfg.use_moment_twist)
        self.pose_frac: torch.Tensor | None = None
        self.neg_counts: dict[str, int] | None = None
        self.register_buffer("logit_scale", torch.tensor([cfg.logit_scale]))

        if cfg.partfield_init:
            load_partfield_weights(self, cfg.partfield_init)

        self.lora_params: list[nn.Parameter] = []
        self._configure_trunk_adaptation(cfg)

    def _configure_trunk_adaptation(self, cfg: Any) -> None:
        """Apply the selected trunk freezing or LoRA adaptation mode."""
        trunk = (self.pvcnn, self.triplane_transformer, self.normals_mlp)
        if cfg.lora_rank > 0:
            for module in trunk:
                if module is not None:
                    module.requires_grad_(False)
            self.lora_params = add_lora(
                self.triplane_transformer.transformer.layers,
                cfg.lora_rank,
                cfg.lora_alpha,
            )
        elif cfg.trunk_last_blocks > 0:
            for module in trunk:
                if module is not None:
                    module.requires_grad_(False)
            tt = self.triplane_transformer
            for module in (
                *tt.transformer.layers[-cfg.trunk_last_blocks :],
                tt.transformer.norm,
                tt.upsampler,
            ):
                module.requires_grad_(True)
        elif cfg.trunk_lr == 0:
            for module in trunk:
                if module is not None:
                    module.requires_grad_(False)

    @staticmethod
    def _loss_weights(cfg: Any) -> dict[str, float]:
        """Return `{term: weight}` for every active loss term."""
        loss_cfg = cfg.loss
        weights: dict[str, float] = {"triplet": float(loss_cfg.triplet)}
        if loss_cfg.use_twist:
            weights["twist"] = float(loss_cfg.twist)
        if loss_cfg.use_cross_pose:
            weights["cross_pose"] = float(loss_cfg.cross_pose)
        if loss_cfg.use_pose_code:
            weights["pose_abs"] = float(loss_cfg.pose_abs)
            weights["pose_rel"] = float(loss_cfg.pose_rel)
        if loss_cfg.use_barrier:
            weights["barrier_bnd"] = float(loss_cfg.barrier_bnd)
            weights["barrier_int"] = float(loss_cfg.barrier_int)
            weights["barrier_pooled"] = float(loss_cfg.barrier_pooled)
            if loss_cfg.use_limit_head:
                weights["limit_reg"] = float(loss_cfg.limit_reg)
        return weights

    # -- lifecycle hooks --

    def on_train_start(self) -> None:
        """Print active loss weights and mirror them to W&B when a W&B logger is attached."""
        if not self.trainer.is_global_zero:
            return
        print("Active loss terms (name | weight):", flush=True)
        for name, weight in self.loss_weights.items():
            print(f"  {name:<22} {weight:>9.4g}", flush=True)
        experiment = getattr(self.logger, "experiment", None)
        exp_config = getattr(experiment, "config", None)
        if exp_config is not None and hasattr(exp_config, "update"):
            exp_config.update(
                {"active_loss_weights": self.loss_weights}, allow_val_change=True
            )

    def on_train_epoch_start(self) -> None:
        """Update `logit_scale` warmup and pose/negative curricula for the new epoch."""
        warmup = self.cfg.logit_scale_warmup_epochs
        frac = 1.0 if warmup <= 0 else min(1.0, self.current_epoch / warmup)
        self.logit_scale.fill_(1.0 + frac * (self.cfg.logit_scale - 1.0))

        ds, epoch = self.cfg.dataset, self.current_epoch
        if self.pose_frac is not None:
            self.pose_frac.fill_(
                ramp(ds.train_pose_frac_start, 1.0, epoch, ds.train_pose_frac_epochs)
            )
        if self.cfg.neg_curriculum_epochs > 0:
            self.neg_counts = neg_counts(self.cfg, epoch)
        if self.trainer.is_global_zero and (
            ds.train_pose_frac_epochs > 0 or self.cfg.neg_curriculum_epochs > 0
        ):
            pose_msg = (
                f"curriculum epoch {epoch}: pose_frac {float(self.pose_frac):.3f}"
                if self.pose_frac is not None
                else f"curriculum epoch {epoch}:"
            )
            print(pose_msg, f"negatives {self.neg_counts}", flush=True)

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Migrate state dict, remap optimizer groups if layout changed, and apply current HPs."""
        strip_sdf_channels(checkpoint["state_dict"], self.cfg.triplane_channels_high)
        groups = [(name, len(params)) for name, params in self.param_groups()]
        opts = checkpoint.get("optimizer_states")
        if not opts:
            return
        saved_groups = [(g["name"], len(g["params"])) for g in opts[0]["param_groups"]]
        if len(opts) != 1 or saved_groups != groups:
            remap_optimizer_state(self, checkpoint)
        impose_resume_hyperparameters(self, checkpoint)

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Stamp the active logger run ID when string-valued (e.g., W&B) for clean resumes."""
        run_id = getattr(self.logger, "version", None)
        if isinstance(run_id, str) and run_id:
            checkpoint["wandb_run_id"] = run_id

    # -- optimizer --

    def param_groups(self) -> list[tuple[str, list[tuple[str, nn.Parameter]]]]:
        """Return trainable parameters grouped by top-level module (plus a `'lora'` group)."""
        modules = [
            ("pvcnn", self.pvcnn),
            ("triplane_transformer", self.triplane_transformer),
            ("twist_head", self.twist_head),
            ("feature_head", self.feature_head),
            ("transport", self.transport),
            ("barrier_head", self.barrier_head),
            ("barrier_geo_head", self.barrier_geo_head),
            ("limit_head", self.limit_head),
            ("normals_mlp", self.normals_mlp),
        ]
        lora_ids = {id(p) for p in self.lora_params}
        groups: list[tuple[str, list[tuple[str, nn.Parameter]]]] = [
            (
                name,
                [
                    (f"{name}.{k}", p)
                    for k, p in module.named_parameters()
                    if p.requires_grad and id(p) not in lora_ids
                ],
            )
            for name, module in modules
            if module is not None
        ]
        names = {id(p): k for k, p in self.named_parameters()}
        groups.append(("lora", [(names[id(p)], p) for p in self.lora_params]))
        return [(name, params) for name, params in groups if params]

    def configure_optimizers(self):
        """Build a single AdamW optimizer with step-level warmup and cosine decay tail."""
        cfg = self.cfg
        param_groups = []
        for name, params in self.param_groups():
            group: dict[str, Any] = {"params": [p for _, p in params], "name": name}
            if name == "lora":
                group["lr"] = cfg.lora_lr
            elif cfg.trunk_lr and name in TRUNK_GROUPS:
                group["lr"] = cfg.trunk_lr
            param_groups.append(group)

        optimizer = AdamW(param_groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
        total_steps = int(self.trainer.estimated_stepping_batches)
        steps_per_epoch = total_steps // self.trainer.max_epochs
        decay_steps = (
            min(cfg.lr_decay_epochs, self.trainer.max_epochs) * steps_per_epoch
        )
        if decay_steps and self.trainer.is_global_zero:
            print(
                f"lr schedule: warmup {cfg.lr_warmup_steps}, cosine tail over steps "
                f"{total_steps - decay_steps}..{total_steps} to {cfg.lr_final_ratio:g}x",
                flush=True,
            )
        scheduler = LambdaLR(
            optimizer,
            lr_schedule(
                cfg.lr_warmup_steps, total_steps, decay_steps, cfg.lr_final_ratio
            ),
        )
        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]

    def ddp_kwargs(self) -> dict[str, Any]:
        """DDP settings tailored for static graphs (disabled under gradient accumulation)."""
        return {
            "find_unused_parameters": False,
            "static_graph": self.cfg.grad_accum_steps == 1,
            "gradient_as_bucket_view": True,
            "broadcast_buffers": False,
        }

    # -- encoding --

    def _normals_planes(
        self, cells: Any, counts: Any, normals: torch.Tensor
    ) -> torch.Tensor:
        """Scatter Fourier-encoded unit normals `(B, N, 3)` onto triplane cells `(B, 3, C_n, R, R)`."""
        unit = F.normalize(normals.float(), dim=-1)
        emb = torch.cat(
            [unit, fourier_encode(unit, self.normals_fourier_bands)], dim=-1
        )
        feats = self.normals_mlp(emb).permute(0, 2, 1)  # (B, branch_dim, N)
        return self.pvcnn.scatter_planes(cells, counts, feats)

    def encode_planes(
        self, pc: torch.Tensor, normals: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Encode normalized point clouds `(B, N, 3)` into triplanes `(B, 3, C, 128, 128)`."""
        cells, counts = self.pvcnn.cells(pc)
        planes = self.pvcnn(pc, cells, counts)
        if self.use_normals_branch:
            if normals is None:
                raise RuntimeError(
                    "use_normals_branch=true requires per-point normals (dataset.return_normals=true)"
                )
            norm_planes = self._normals_planes(cells, counts, normals).to(planes.dtype)
            planes = torch.cat([planes, norm_planes], dim=2)
        return self.triplane_transformer(planes)

    def _encode_inputs(
        self, pc: torch.Tensor, normals: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Optionally subsample encoder inputs during training while scoring losses on all points."""
        n_enc = self.encode_points
        if not self.training or n_enc <= 0 or n_enc >= pc.shape[1]:
            return pc, normals
        batch_size, n_pts = pc.shape[0], pc.shape[1]
        idx = torch.argsort(torch.rand(batch_size, n_pts, device=pc.device), dim=1)[
            :, :n_enc
        ]
        gather = idx.unsqueeze(-1).expand(-1, -1, 3)
        sub_normals = None if normals is None else normals.gather(1, gather)
        return pc.gather(1, gather), sub_normals

    def encode_points_feats(
        self, pc: torch.Tensor, normals: torch.Tensor | None
    ) -> torch.Tensor:
        """Encode `pc` `(B, N, 3)` into triplanes and sample point features `(B, N, C)`."""
        planes = self.encode_planes(*self._encode_inputs(pc, normals))
        return sample_triplane_feat(planes, pc)

    # -- data --

    def _make_loader(
        self, cfg: Any, is_train: bool, n_workers: int, batch_size: int
    ) -> DataLoader:
        """Build a rank-sharded train or validation DataLoader with deterministic worker RNGs."""
        world, rank = self.trainer.world_size, self.trainer.global_rank
        dataset = build_dataset(cfg, is_train=is_train)
        if is_train and cfg.dataset.train_pose_frac_epochs > 0:
            self.pose_frac = torch.tensor(
                ramp(
                    cfg.dataset.train_pose_frac_start,
                    1.0,
                    self.current_epoch,
                    cfg.dataset.train_pose_frac_epochs,
                )
            ).share_memory_()
            for member in getattr(dataset, "datasets", [dataset]):
                member.pose_frac = self.pose_frac
        if is_train and n_workers == 0:
            for idx, member in enumerate(getattr(dataset, "datasets", [dataset])):
                member.rng = np.random.default_rng([self.cfg.seed, rank, idx])

        if is_train:
            split: dict[str, Any] = {
                "sampler": train_sampler(dataset, world, rank, self.cfg.seed),
                "batch_size": batch_size,
            }
        elif world > 1:
            split = {
                "batch_sampler": val_batches(len(dataset), world, rank, batch_size)
            }
        else:
            split = {"shuffle": False, "batch_size": batch_size}

        return DataLoader(
            dataset,
            **split,
            num_workers=n_workers,
            pin_memory=True,
            collate_fn=collate_samples,
            timeout=1800 if n_workers > 0 else 0,
            worker_init_fn=partial(dataloader_worker_init, rank=rank),
            multiprocessing_context="forkserver" if n_workers > 0 else None,
            persistent_workers=is_train and n_workers > 0,
            prefetch_factor=2 if n_workers > 0 else None,
        )

    def train_dataloader(self) -> DataLoader:
        ds = self.cfg.dataset
        return self._make_loader(
            self.cfg, True, ds.train_num_workers, ds.train_batch_size
        )

    def val_dataloader(self) -> list[DataLoader]:
        """Return one validation DataLoader per configured pose in `dataset.val_poses`."""
        ds = self.cfg.dataset
        poses = val_pose_list(self.cfg)
        if not poses:
            cfgs = [self.cfg]
        else:
            cfgs = []
            for pose in poses:
                pose_cfg = OmegaConf.merge(self.cfg, {})
                OmegaConf.set_readonly(pose_cfg, False)
                pose_cfg.dataset.eval_pose = pose
                cfgs.append(pose_cfg)
        return [
            self._make_loader(c, False, ds.val_num_workers, ds.val_batch_size)
            for c in cfgs
        ]

    # -- losses --

    def _step_losses(
        self, batch: dict[str, Any], train: bool
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], torch.Tensor | None]:
        """Run forward pass and compute active loss terms, diagnostics, and origin-reduced twists."""
        loss_cfg = self.cfg.loss
        point_feats = self.encode_points_feats(
            batch["pc"], batch.get("normals")
        )  # (B, N, C)

        raw: dict[str, torch.Tensor] = {}
        raw["triplet"], acc, acc_closest, hier_align = calc_triplet_loss(
            self.cfg,
            self.logit_scale,
            point_feats,
            batch["pc"],
            batch["part_id"],
            batch["triplet_art_anchor_idx"],
            batch["triplet_art_positive_idx"],
            batch["triplet_art_negative_idx"],
            batch["kinematic_distance"],
            counts=self.neg_counts
            if train and self.cfg.neg_curriculum_epochs > 0
            else None,
        )
        metrics: dict[str, Any] = {
            "infonce_acc": acc.detach(),
            "infonce_acc_closest": acc_closest.detach(),
            "infonce_hier_align": hier_align,
        }

        twists_origin: torch.Tensor | None = None
        if self.twist_head is not None:
            twists = self.twist_head(point_feats)  # (B, N, 6)
            if self.use_moment_twist:
                target = moment_at_points(batch["twists"], batch["pc"])
                twists_origin = origin_from_moment(twists, batch["pc"])
                metrics["twist_mse_moment"] = ((twists.detach() - target) ** 2).mean()
            else:
                target, twists_origin = batch["twists"], twists
            weights = None
            if loss_cfg.twist_part_balance > 0:
                weights = part_balance_weights(
                    batch["part_id"].reshape(twists.shape[0], -1),
                    batch["kinematic_distance"].shape[1],
                    loss_cfg.twist_part_balance,
                )  # (B, N)
            raw["twist"] = calc_twist_loss(
                twists,
                target,
                loss_cfg.twist_loss_type,
                loss_cfg.twist_smooth_l1_beta,
                weights,
            )
            metrics["twist_mse"] = (
                (twists_origin.detach() - batch["twists"]) ** 2
            ).mean()

        feats_pair: torch.Tensor | None = None
        if train and (
            loss_cfg.use_cross_pose or (loss_cfg.use_pose_code and "pc_pair" in batch)
        ):
            feats_pair = self.encode_points_feats(
                batch["pc_pair"], batch.get("normals_pair")
            )
        if train and loss_cfg.use_cross_pose:
            raw["cross_pose"], xpose_acc, xpose_acc_closest = calc_cross_pose_infonce(
                self.cfg,
                self.logit_scale,
                point_feats,
                feats_pair,
                batch["pc_pair"],
                batch["part_id"],
                batch["triplet_art_anchor_idx"],
                batch["triplet_art_negative_idx"],
                batch["kinematic_distance"],
            )
            metrics["xpose_acc"] = xpose_acc.detach()
            metrics["xpose_acc_closest"] = xpose_acc_closest.detach()
        if loss_cfg.use_pose_code:
            pose_losses, pose_metrics = calc_pose_code_loss(
                self.cfg, point_feats, batch, feats_pair
            )
            raw.update(pose_losses)
            metrics.update(pose_metrics)

        if self.use_barrier:
            embeddings = self.feature_head(point_feats)  # (B, N, D)
            keys = ("theta_min", "theta_max", "theta", "joint_scale", "joint_class")
            n_points = embeddings.shape[1]
            sub = {k: batch[k] for k in keys}
            b_embeddings, b_twists = embeddings, twists_origin
            if 0 < loss_cfg.barrier_num_points < n_points:
                idx = torch.randperm(n_points, device=embeddings.device)[
                    : loss_cfg.barrier_num_points
                ]
                b_embeddings, b_twists = embeddings[:, idx], twists_origin[:, idx]
                sub = {k: batch[k][:, idx] for k in keys}
            raw["barrier_bnd"], raw["barrier_int"] = calc_barrier_loss(
                self.barrier_head,
                self.transport,
                sub["theta_min"],
                sub["theta_max"],
                sub["theta"],
                sub["joint_scale"],
                b_embeddings,
                b_twists,
                sub["joint_class"],
            )
            geometry = (
                None
                if self.barrier_geo_head is None
                else (self.barrier_geo_head, batch["pc"], batch["normals"])
            )
            pooled_bnd, pooled_sdf = calc_barrier_loss_pooled(
                self.barrier_head,
                self.transport,
                batch["theta_min"],
                batch["theta_max"],
                batch["theta"],
                batch["joint_scale"],
                embeddings,
                twists_origin,
                batch["part_id"],
                batch["joint_class"],
                batch["kinematic_distance"].shape[1],
                geometry=geometry,
            )
            raw["barrier_pooled"] = (
                pooled_bnd * loss_cfg.barrier_bnd + pooled_sdf * loss_cfg.barrier_int
            )
            if self.limit_head is not None:
                raw["limit_reg"] = calc_limit_regression_pooled(
                    self.limit_head,
                    batch["theta_min"],
                    batch["theta_max"],
                    batch["theta"],
                    batch["joint_scale"],
                    embeddings,
                    twists_origin,
                    batch["part_id"],
                    batch["joint_class"],
                    batch["kinematic_distance"].shape[1],
                )
        return raw, metrics, twists_origin

    def _weighted(self, raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Scale each computed raw loss by its configured weight."""
        return {k: raw[k] * w for k, w in self.loss_weights.items() if k in raw}

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        del batch_idx
        raw, metrics, _ = self._step_losses(batch, train=True)
        weighted = self._weighted(raw)
        loss = sum(weighted.values())
        every = self.cfg.log_grad_conflict_every
        if (
            every > 0
            and self._logs_this_step(every)
            and not self.trainer.fit_loop._should_accumulate()
        ):
            self._log_grad_conflict(weighted)

        batch_size = batch["pc"].shape[0]
        self.log(
            "train/loss_step",
            loss.detach(),
            on_step=True,
            on_epoch=False,
            batch_size=batch_size,
        )
        logs: dict[str, Any] = {"train/loss_epoch": loss.detach()}
        logs.update({f"train/loss_{k}": v.detach() for k, v in weighted.items()})
        logs.update({f"train/{k}": v for k, v in metrics.items()})
        self.log_dict(
            logs, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size
        )
        return loss

    def _logs_this_step(self, every: int) -> bool:
        return (self.global_step + 1) % every == 0

    def _log_grad_conflict(self, weighted: dict[str, torch.Tensor]) -> None:
        if not self.trainer.is_global_zero:
            return
        logs = grad_conflict(
            weighted, [p for p in self.parameters() if p.requires_grad]
        )
        self.log_dict(logs, on_step=True, on_epoch=False, rank_zero_only=True)

    def on_before_optimizer_step(self, optimizer) -> None:
        every = self.cfg.log_optim_every
        if (
            every <= 0
            or not self._logs_this_step(every)
            or not self.trainer.is_global_zero
        ):
            return
        self.log_dict(
            optimizer_stats(optimizer),
            on_step=True,
            on_epoch=False,
            rank_zero_only=True,
        )

    @torch.no_grad()
    def validation_step(
        self, batch: dict[str, Any], batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        """Evaluate active single-pose losses and Varignon residual with a deterministic RNG stream."""
        poses = val_pose_list(self.cfg)
        prefix = VAL_POSE_PREFIX[poses[dataloader_idx]] if poses else "val"
        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            seed = hash(
                (self.cfg.seed, dataloader_idx, batch_idx, self.trainer.global_rank)
            ) % (2**63)
            torch.manual_seed(seed)
            raw, metrics, twists = self._step_losses(batch, train=False)
            if twists is not None:
                metrics["varignon_residual"] = calc_varignon_residual(
                    twists, batch["pc"], batch["part_id"]
                )
        weighted = self._weighted(raw)
        logs: dict[str, Any] = {f"{prefix}/loss": sum(weighted.values())}
        logs.update({f"{prefix}/loss_{k}": v for k, v in weighted.items()})
        logs.update({f"{prefix}/{k}": v for k, v in metrics.items()})
        self.log_dict(
            logs,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch["pc"].shape[0],
            add_dataloader_idx=False,
        )
