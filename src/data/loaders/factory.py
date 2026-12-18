"""Build single-corpus or multi-corpus `ConcatDataset` instances from `cfg.dataset`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import OmegaConf
from torch.utils.data import ConcatDataset, Dataset

from src.data.loaders.corpora import CORPORA

LOADERS = {cls.DATASET_NAME: cls for cls, _ in CORPORA.values()}
DATA_PATHS = {cls.DATASET_NAME: path for cls, path in CORPORA.values()}
TRAIN_ROLES = ("train",)
EVAL_ROLES = ("val", "test")

__all__ = [
    "CORPORA",
    "DATA_PATHS",
    "EVAL_ROLES",
    "LOADERS",
    "TRAIN_ROLES",
    "build_dataset",
    "discover_members",
    "parse_list_name",
]


def _build_single(cfg: Any, is_train: bool) -> Dataset:
    data_type = cfg.dataset.data_type
    if data_type not in LOADERS:
        raise ValueError(
            f"Unknown dataset.data_type={data_type!r}: expected one of {sorted(LOADERS)}"
        )
    return LOADERS[data_type](cfg, is_train=is_train)


def _cfg_with_member(cfg: Any, member: dict[str, Any]):
    merged = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    OmegaConf.set_struct(merged, False)
    return OmegaConf.merge(merged, {"dataset": member})


def parse_list_name(name: str) -> tuple[str, str] | None:
    """Parse `<corpus>_<role>.json` into `(corpus, role)` (longest prefix match), or `None`."""
    stem = Path(name).stem
    for corpus in sorted(CORPORA, key=len, reverse=True):
        prefix = corpus + "_"
        if stem.startswith(prefix):
            role = stem[len(prefix) :]
            if role in TRAIN_ROLES + EVAL_ROLES:
                return corpus, role
    return None


def discover_members(list_dir: str | Path, is_train: bool) -> list[dict[str, Any]]:
    """Discover per-corpus `dataset.*` override dicts from `<corpus>_<role>.json` files."""
    directory = Path(list_dir)
    wanted = TRAIN_ROLES if is_train else EVAL_ROLES
    found: dict[str, str] = {}
    unknown: list[str] = []
    for path in sorted(directory.glob("*.json")):
        parsed = parse_list_name(path.name)
        if parsed is None:
            unknown.append(path.name)
            continue
        corpus, role = parsed
        if role in wanted:
            if corpus in found:
                raise ValueError(
                    f"{directory}: {corpus} has both {found[corpus]} and {path.name}"
                )
            found[corpus] = path.name
    if unknown:
        raise ValueError(f"{directory}: cannot resolve corpus from {unknown}")
    if not found:
        raise ValueError(
            f"{directory}: no {'train' if is_train else 'val/test'} list found"
        )
    return [
        {
            "data_type": CORPORA[corpus][0].DATASET_NAME,
            "data_path": CORPORA[corpus][1],
            "train_list": found[corpus] if is_train else "",
            "val_list": "" if is_train else found[corpus],
        }
        for corpus in sorted(found)
    ]


def build_dataset(cfg: Any, is_train: bool = True) -> Dataset:
    """Construct the dataset for a training or validation split."""
    if cfg.dataset.data_type != "data_list":
        return _build_single(cfg, is_train)
    list_dir = cfg.dataset.list_dir
    sub_datasets = [
        _build_single(_cfg_with_member(cfg, member), is_train)
        for member in discover_members(list_dir, is_train)
    ]
    split = "train" if is_train else "val"
    summary = ", ".join(f"{d.DATASET_NAME}={len(d)}" for d in sub_datasets)
    print(
        f"{split} {Path(list_dir.rstrip('/')).name} dataset len: "
        f"{sum(len(d) for d in sub_datasets)} ({summary})"
    )
    return ConcatDataset(sub_datasets) if len(sub_datasets) > 1 else sub_datasets[0]
