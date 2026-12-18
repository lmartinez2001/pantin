"""URDFDataset split lists: the part-count cap applies to train lists only, so an eval split is the whole list."""

from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from src.data.loaders.factory import build_dataset


def build(group, is_train, **overrides):
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(Path("configs").resolve())):  # fmt: skip
        cfg = compose(config_name="config", overrides=[f"dataset={group}"] + [f"{k}={v}" for k, v in overrides.items()])  # fmt: skip
    return build_dataset(cfg, is_train=is_train)


def test_eval_splits_are_the_whole_list():
    """artiverse_test names 673 objects; 34 of them have more than 16 parts and are still scored."""
    assert len(build("artiverse_test", is_train=False)) == 673
    assert len(build("partnet_test", is_train=False)) == 77
    assert len(build("acd_test", is_train=False)) == 135


def test_train_split_keeps_the_part_cap():
    """artiverse_train: 4,228 listed, 149 above 16 parts."""
    assert len(build("artiverse", is_train=True)) == 4228 - 149
    assert len(build("artiverse", is_train=True, **{"dataset.max_parts": 0})) == 4228
    assert len(build("artiverse", is_train=False)) == 498
