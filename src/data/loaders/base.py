"""Layout-agnostic URDF dataset for posing, sampling, pairing, and augmenting articulated objects."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.kinematics import link_kinematics, link_transforms
from src.data.loaders.augmentation import (
    apply_similarity,
    draw_similarity,
    normalize_bbox,
    random_z90,
    relative_pose_affine,
)
from src.data.loaders.sampling import (
    concat_link_meshes,
    point_counts_by_area,
    sample_articulation_triplet,
    sample_link_points,
)
from src.data.precomputed import is_precomputed
from src.data.precomputed import load_asset as load_precomputed_asset
from src.data.urdf_asset import asset_from_urdf, unit_rows
from src.joints import NORMALIZE_PADDING

PART_COUNT_DIR = Path("./configs/part_counts")
EVAL_POSES = ("random", "max", "min", "zero")
POSE_DISTS = ("uniform", "beta", "rest", "min")
PAIR_COUPLINGS = ("independent", "small_gap")
PRECOMPUTED_MODES = ("always", "auto", "never")
LOAD_ATTEMPTS = 8


@dataclass(slots=True)
class PosedMesh:
    """One link's geometry in the posed, normalized object frame."""

    vertices: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (F, 3) int32
    face_cdf: np.ndarray  # (F,) float32
    face_normals: np.ndarray  # (F, 3) float32 unit
    area: float


class URDFDataset(torch.utils.data.Dataset):
    """Base dataset shared by all URDF corpora; corpus entries set `URDF_FILENAME`, `MESH_DIR`, `DATASET_NAME`."""

    URDF_FILENAME: str | None = None
    MESH_DIR: str | None = None
    DATASET_NAME: str | None = None

    def __init__(self, cfg: Any, is_train: bool = True) -> None:
        super().__init__()
        self.cfg = cfg
        self.is_train = is_train
        ds = cfg.dataset
        self.data_path = Path(ds.data_path)
        self.pc_num_pts = int(ds.pc_num_pts)
        self.n_art_anchor = int(ds.n_art_anchor)
        self.n_neg_pairs = int(ds.n_neg_pairs)
        self.seed = int(cfg.seed)
        self.rng = np.random.default_rng(self.seed)
        if ds.use_precomputed not in PRECOMPUTED_MODES:
            raise ValueError(
                f"dataset.use_precomputed={ds.use_precomputed!r}: expected one of {PRECOMPUTED_MODES}"
            )
        self.use_precomputed = ds.use_precomputed
        self._asset_cache: tuple[str | None, Any] = (None, None)
        self.return_normals = bool(ds.return_normals)
        self.return_mesh = bool(ds.return_mesh)

        self._init_pose_and_augmentation(cfg, is_train)
        self.data_list = self._filter_by_part_count(self._load_split_uids())
        print(
            f"{'train' if is_train else 'val'} {self.DATASET_NAME} dataset len:",
            len(self.data_list),
        )

    def _init_pose_and_augmentation(self, cfg: Any, is_train: bool) -> None:
        """Validate and store pose-distribution, pairing, and train-only augmentation settings."""
        ds, augment = cfg.dataset, cfg.augment
        for key, allowed in (
            ("eval_pose", EVAL_POSES),
            ("train_pose_dist", POSE_DISTS),
            ("pair_coupling", PAIR_COUPLINGS),
        ):
            if getattr(ds, key) not in allowed:
                raise ValueError(
                    f"dataset.{key}={getattr(ds, key)!r}: expected one of {allowed}"
                )

        self.eval_pose = ds.eval_pose
        self.pose_dist = ds.train_pose_dist if is_train else "uniform"
        self.pose_beta = (ds.train_pose_beta_a, ds.train_pose_beta_b)
        self.rest_prob = ds.train_rest_prob if is_train else 0.0
        self.pose_frac: torch.Tensor | None = None
        self.pair_correspondence = bool(
            ds.sample_pair and ds.pair_correspondence and is_train
        )
        self.independent_pair = bool(ds.sample_pair and not ds.pair_correspondence)
        self.pair_coupling = ds.pair_coupling
        self.pair_gap_frac = ds.pair_gap_frac
        self.pair_global_prob = ds.pair_global_prob
        self.pair_rest_prob = ds.pair_rest_prob

        self.augment_global_se3 = bool(augment.global_se3 and is_train)
        self.augment_rot_z90 = bool(augment.rot_z90 and is_train)
        if self.augment_rot_z90 and self.augment_global_se3:
            raise ValueError("augment.rot_z90 and augment.global_se3 are exclusive")
        self.augment_pair_rot_independent = bool(
            augment.pair_rot_independent
            and self.augment_rot_z90
            and self.pair_correspondence
        )
        if self.augment_pair_rot_independent and cfg.loss.use_barrier:
            raise ValueError(
                "augment.pair_rot_independent requires loss.use_barrier=false"
            )
        self.augment_rot_max_deg = augment.rot_max_deg
        self.augment_trans_max = augment.trans_max
        self.augment_random_translation = bool(augment.random_translation and is_train)
        self.augment_translation_std = augment.translation_std
        self.augment_random_scale = bool(augment.random_scale and is_train)
        self.augment_scale_std = augment.scale_std
        self.augment_scale_clip_sigma = augment.scale_clip_sigma
        self.augment_transform = (
            self.augment_global_se3
            or self.augment_rot_z90
            or self.augment_random_translation
            or self.augment_random_scale
        )

    # -- split discovery --

    def _filter_by_part_count(self, uids: list[str]) -> list[str]:
        max_parts = self.cfg.dataset.max_parts
        if max_parts <= 0 or not self.is_train:
            return uids
        counts = self._part_counts()
        return [u for u in uids if counts[u] <= max_parts]

    def _part_counts(self) -> dict[str, int]:
        return json.loads((PART_COUNT_DIR / f"{self.DATASET_NAME}.json").read_text())

    def _load_split_uids(self) -> list[str]:
        ds = self.cfg.dataset
        list_name = ds.train_list if self.is_train else ds.val_list
        if ds.list_dir and list_name:
            return json.loads((Path(ds.list_dir) / list_name).read_text())
        on_disk = {
            p.parent.name for p in self.data_path.glob(f"*/{self.URDF_FILENAME}")
        }
        if not on_disk:
            raise FileNotFoundError(f"No {self.URDF_FILENAME} under {self.data_path}")
        uids = sorted(on_disk & self._part_counts().keys())
        if ds.max_samples > 0:
            uids = uids[: ds.max_samples]
        order = np.random.default_rng(self.seed).permutation(len(uids))
        shuffled = [uids[i] for i in order]
        n_val = round(len(shuffled) * ds.val_fraction)
        if 0 < ds.val_fraction < 1.0:
            n_val = min(max(n_val, 1), len(shuffled) - 1)
        return shuffled[n_val:] if self.is_train else shuffled[:n_val]

    def __len__(self) -> int:
        return len(self.data_list)

    # -- asset loading --

    def asset(self, uid: str):
        """Load and single-entry-cache the `PrecomputedAsset` for `uid`."""
        if self._asset_cache[0] == uid:
            return self._asset_cache[1]
        obj_dir = self.data_path / uid
        if self.use_precomputed != "never" and is_precomputed(obj_dir, uid):
            loaded = load_precomputed_asset(obj_dir, uid)
        elif self.use_precomputed == "always":
            raise FileNotFoundError(
                f"use_precomputed=always but {uid} has no precomputed asset"
            )
        else:
            loaded = asset_from_urdf(
                obj_dir, uid, self.URDF_FILENAME, self.MESH_DIR, self.DATASET_NAME
            )
        self._asset_cache = (uid, loaded)
        return loaded

    # -- pose sampling & forward kinematics --

    def _joint_value(self, lower: float, upper: float, bounded: bool) -> float:
        if self.eval_pose == "max":
            return upper
        if self.eval_pose in ("min", "zero"):
            return lower if self.eval_pose == "min" else 0.0
        if self.pose_dist == "rest":
            return 0.0
        if self.pose_dist == "min":
            return lower
        if self.pose_dist == "beta" and bounded:
            t = float(self.rng.beta(*self.pose_beta))
            if self.pose_frac is not None:
                t *= float(self.pose_frac)
            return lower + (upper - lower) * t
        if bounded and self.pose_frac is not None:
            return lower + (upper - lower) * float(self.pose_frac) * float(
                self.rng.uniform()
            )
        return float(self.rng.uniform(lower, upper))

    def draw_pose(self, asset) -> np.ndarray:
        """Sample a joint configuration `theta` `(L,)` float64 (zero on fixed/root links)."""
        theta = np.zeros(asset.n_links)
        if self.rest_prob and self.rng.random() < self.rest_prob:
            return theta
        for idx in asset.actuated:
            theta[idx] = self._joint_value(
                float(asset.theta_min[idx, 0]),
                float(asset.theta_max[idx, 0]),
                bounded=asset.joint_types[idx] != "continuous",
            )
        return theta

    def draw_paired_pose(self, asset, theta: np.ndarray) -> np.ndarray:
        """Sample a second configuration for cross-pose pairs (`independent` or `small_gap`)."""
        if self.pair_coupling == "independent":
            return self.draw_pose(asset)
        out = np.zeros(asset.n_links)
        for idx in asset.actuated:
            lo, hi = float(asset.theta_min[idx, 0]), float(asset.theta_max[idx, 0])
            if self.rng.random() < self.pair_global_prob:
                out[idx] = self.rng.uniform(lo, hi)
            else:
                step = self.rng.normal(0.0, self.pair_gap_frac * (hi - lo))
                out[idx] = np.clip(theta[idx] + step, lo, hi)
        return out

    def pose_asset(self, asset, theta: np.ndarray, meshes: bool = True):
        """Pose and normalize `asset` at `theta` `(L,)`, returning `(link_meshes | None, metadata)`."""
        world = link_transforms(asset, theta)
        posed = []
        for link in asset.links:
            mat = world[link.link_idx] @ link.rest_transform_inv
            posed.append(
                (
                    link,
                    mat,
                    link.vertices.astype(np.float64) @ mat[:3, :3].T + mat[:3, 3],
                )
            )
        all_verts = np.concatenate([verts for _, _, verts in posed])
        center, scale = normalize_bbox(all_verts, NORMALIZE_PADDING)

        meta = dict(asset.meta["metadata"])
        twists, tmin, tmax, tval, jscale, jclass = link_kinematics(
            asset, world, theta, center, scale
        )
        meta.update(
            kinematic_distance=asset.kinematic_distance,
            joint_value=theta.tolist(),
            norm_center=center.astype(np.float32),
            norm_scale=np.float32(scale),
            link_world_transforms=world,
            link_twists=twists,
            link_theta_min=tmin,
            link_theta_max=tmax,
            link_theta=tval,
            link_joint_scale=jscale,
            link_joint_class=jclass,
            mesh_link_names=[link.link_name for link in asset.links],
        )
        mesh_links = {link.link_idx for link in asset.links}
        meta["part_properties"] = [
            dict(part, joint_value=float(theta[i]), has_mesh=i in mesh_links)
            for i, part in enumerate(meta["part_properties"])
        ]
        if not meshes:
            return None, meta
        link_meshes = [
            (
                link.link_idx,
                link.link_name,
                PosedMesh(
                    vertices=((verts - center) * scale).astype(np.float32),
                    faces=link.faces,
                    face_cdf=link.face_cdf,
                    face_normals=unit_rows(link.face_normals @ mat[:3, :3].T),
                    area=link.area,
                ),
            )
            for link, mat, verts in posed
        ]
        return link_meshes, meta

    # -- sampling & augmentation delegates --

    def _point_counts_by_area(self, areas) -> np.ndarray:
        return point_counts_by_area(areas, self.pc_num_pts)

    def sample_points(
        self,
        link_meshes,
        link_part_ids,
        want_normals: bool = False,
        want_faces: bool = False,
    ):
        return sample_link_points(
            self.rng,
            link_meshes,
            link_part_ids,
            self.pc_num_pts,
            want_normals,
            want_faces,
        )

    @staticmethod
    def concat_link_meshes(link_meshes):
        return concat_link_meshes(link_meshes)

    def _sample_articulation_triplet(self, part_ids: np.ndarray, uid: str):
        return sample_articulation_triplet(
            self.rng, part_ids, self.n_art_anchor, self.n_neg_pairs, uid
        )

    def _draw_similarity(self):
        return draw_similarity(
            self.rng,
            global_se3=self.augment_global_se3,
            rot_z90=self.augment_rot_z90,
            rot_max_deg=self.augment_rot_max_deg,
            trans_max=self.augment_trans_max,
            random_translation=self.augment_random_translation,
            translation_std=self.augment_translation_std,
            random_scale=self.augment_random_scale,
            scale_std=self.augment_scale_std,
            scale_clip_sigma=self.augment_scale_clip_sigma,
        )

    def _apply_similarity(self, points, normals, metadata, rot, jitter, trans):
        return apply_similarity(
            points,
            normals,
            metadata,
            rot,
            jitter,
            trans,
            global_se3=self.augment_global_se3,
        )

    def _corresponding_pair(self, asset, theta, points, normals, part_ids, meta_a):
        """Re-pose sampled points into a second configuration keeping 1-to-1 point correspondence."""
        theta_b = (
            np.zeros_like(theta)
            if self.rng.random() < self.pair_rest_prob
            else self.draw_paired_pose(asset, theta)
        )
        _, meta_b = self.pose_asset(asset, theta_b, meshes=False)
        lin, off, rot = relative_pose_affine(
            meta_a["link_world_transforms"],
            meta_b["link_world_transforms"],
            float(meta_a["norm_scale"]),
            meta_a["norm_center"].astype(np.float64),
            float(meta_b["norm_scale"]),
            meta_b["norm_center"].astype(np.float64),
        )
        points_pair = (
            np.einsum("nij,nj->ni", lin[part_ids], points.astype(np.float64))
            + off[part_ids]
        )
        normals_pair = (
            np.einsum("nij,nj->ni", rot[part_ids], normals.astype(np.float64))
            if normals is not None
            else None
        )
        return (
            points_pair.astype(np.float32),
            None if normals_pair is None else normals_pair.astype(np.float32),
            meta_b["link_theta"][part_ids],
        )

    # -- sample assembly --

    def _load_sample(self, idx: int) -> dict[str, Any]:
        uid = self.data_list[idx]
        asset = self.asset(uid)
        theta = self.draw_pose(asset)
        link_meshes, meta = self.pose_asset(asset, theta)
        points, part_ids, normals, face_index = self.sample_points(
            link_meshes, meta["link_part_ids"], self.return_normals, self.return_mesh
        )
        mesh = self.concat_link_meshes(link_meshes) if self.return_mesh else None

        corr_pair = (
            self._corresponding_pair(asset, theta, points, normals, part_ids, meta)
            if self.pair_correspondence
            else None
        )
        rot = np.eye(3, dtype=np.float32)
        trans = np.zeros(3, dtype=np.float32)
        scale = np.float32(1.0)
        draw = None
        if self.augment_transform:
            draw = self._draw_similarity()
            points, normals, meta, rot_f64, trans_f64, scale_f64 = (
                self._apply_similarity(points, normals, meta, *draw)
            )
            rot = rot_f64.astype(np.float32)
            trans = trans_f64.astype(np.float32)
            scale = np.float32(scale_f64)
            if mesh is not None:
                mesh = ((mesh[0] @ (scale * rot).T + trans).astype(np.float32), mesh[1])
        anchor_idx, pos_idx, neg_idx = self._sample_articulation_triplet(part_ids, uid)

        sample: dict[str, Any] = {
            "uid": uid,
            "pc": torch.from_numpy(points),
            "part_id": torch.from_numpy(part_ids),
            "triplet_art_anchor_idx": anchor_idx,
            "triplet_art_positive_idx": pos_idx,
            "triplet_art_negative_idx": neg_idx,
            "kinematic_distance": torch.from_numpy(
                np.asarray(meta["kinematic_distance"], np.float32)
            ),
            "twists": torch.from_numpy(meta["link_twists"][part_ids]),
            "theta_min": torch.from_numpy(meta["link_theta_min"][part_ids]),
            "theta_max": torch.from_numpy(meta["link_theta_max"][part_ids]),
            "theta": torch.from_numpy(meta["link_theta"][part_ids]),
            "joint_scale": torch.from_numpy(meta["link_joint_scale"][part_ids]),
            "joint_class": torch.from_numpy(meta["link_joint_class"][part_ids]),
            "norm_center": torch.from_numpy(meta["norm_center"]),
            "norm_scale": torch.tensor(meta["norm_scale"]),
            "aug_rotation": torch.from_numpy(rot),
            "aug_translation": torch.from_numpy(trans),
            "aug_scale": torch.tensor(scale),
        }
        if not self.is_train:
            sample.update(
                link_names=meta["all_link_names"],
                mesh_link_names=meta["mesh_link_names"],
                part_link_names=meta["part_link_names"],
                link_part_ids=meta["link_part_ids"],
                parent_link=meta["parent_link"],
                joint_name=meta["joint_name"],
                joint_type=meta["joint_type"],
                joint_value=meta["joint_value"],
                part_properties=meta["part_properties"],
                root_link=meta["root_link"],
            )
        if normals is not None:
            sample["normals"] = torch.from_numpy(normals)
        if mesh is not None:
            sample["mesh_vertices"] = torch.from_numpy(mesh[0])
            sample["mesh_faces"] = torch.from_numpy(mesh[1])
            sample["point_face_index"] = torch.from_numpy(face_index)

        rot_pair, trans_pair, scale_pair = rot, trans, scale
        if corr_pair is not None:
            points_pair, normals_pair, theta_pair = corr_pair
            part_ids_pair = part_ids
            if self.augment_pair_rot_independent:
                rot_pair = random_z90(self.rng).astype(np.float32)
            if self.augment_global_se3 and draw is not None:
                points_pair, normals_pair, _, _, trans_p64, scale_p64 = (
                    self._apply_similarity(points_pair, normals_pair, None, *draw)
                )
                trans_pair = trans_p64.astype(np.float32)
                scale_pair = np.float32(scale_p64)
            elif self.augment_transform:
                points_pair = (points_pair @ (scale * rot_pair).T + trans).astype(
                    np.float32
                )
                if normals_pair is not None:
                    normals_pair = (normals_pair @ rot_pair.T).astype(np.float32)
            if normals_pair is not None:
                sample["normals_pair"] = torch.from_numpy(normals_pair)
        elif self.independent_pair:
            theta_pair_cfg = self.draw_paired_pose(asset, theta)
            meshes_pair, meta_pair = self.pose_asset(asset, theta_pair_cfg)
            points_pair, part_ids_pair, _, _ = self.sample_points(
                meshes_pair, meta_pair["link_part_ids"]
            )
            if self.augment_transform:
                points_pair = (points_pair @ (scale * rot).T + trans).astype(np.float32)
            theta_pair = meta_pair["link_theta"][part_ids_pair]
        else:
            return sample

        sample.update(
            pc_pair=torch.from_numpy(points_pair),
            aug_rotation_pair=torch.from_numpy(rot_pair),
            aug_translation_pair=torch.from_numpy(trans_pair),
            aug_scale_pair=torch.tensor(scale_pair),
            part_id_pair=torch.from_numpy(part_ids_pair),
            theta_pair=torch.from_numpy(theta_pair),
        )
        return sample

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if not self.is_train:
            self.rng = np.random.default_rng([self.seed, idx])
            return self._load_sample(idx)
        # During DDP training, replace unloadable assets instead of crashing a single worker.
        for attempt in range(LOAD_ATTEMPTS):
            sample_idx = idx if attempt == 0 else int(self.rng.integers(len(self)))
            try:
                return self._load_sample(sample_idx)
            except Exception as exc:
                print(
                    f"skipping {self.DATASET_NAME} uid={self.data_list[sample_idx]}: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
        raise RuntimeError(
            f"{self.DATASET_NAME}: {LOAD_ATTEMPTS} samples in a row failed to load"
        )
