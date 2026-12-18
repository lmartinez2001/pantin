"""src/data/loaders/samplers.py: the train sampler is Lightning's injected DistributedSampler index for index
(2 ranks x 2 epochs), and the val batches cover every object once with the same batch count on every rank."""

import pytest
import torch
from lightning.pytorch.trainer.connectors.data_connector import _get_distributed_sampler
from lightning.pytorch.trainer.states import RunningStage
from torch.utils.data import DataLoader

from src.data.loaders.samplers import train_sampler, val_batches


def test_train_sampler_matches_lightnings_injected_one(monkeypatch):
    dataset = list(range(77))
    monkeypatch.setenv("PL_GLOBAL_SEED", "42")  # what seed_everything(42) exports
    for rank in range(2):
        lightning = _get_distributed_sampler(DataLoader(dataset, shuffle=True), shuffle=True, overfit_batches=0,
                                             mode=RunningStage.TRAINING, num_replicas=2, rank=rank)  # fmt: skip
        ours = train_sampler(dataset, 2, rank, 42)
        for epoch in range(2):
            lightning.set_epoch(epoch)
            ours.set_epoch(epoch)
            assert list(ours) == list(lightning) and len(list(ours)) == 39, (
                rank,
                epoch,
            )


def test_one_rank_keeps_lightnings_seeded_order_whatever_the_global_rng_does(
    monkeypatch,
):
    """One visible GPU ran DDPStrategy(devices=1) before, so Lightning injected DistributedSampler(num_replicas=1):
    the same seeded order, no padding, unmoved by draws from the global torch RNG (val worker seeds, resume)."""
    dataset = list(range(77))
    monkeypatch.setenv("PL_GLOBAL_SEED", "42")
    lightning = _get_distributed_sampler(DataLoader(dataset, shuffle=True), shuffle=True, overfit_batches=0,
                                         mode=RunningStage.TRAINING, num_replicas=1, rank=0)  # fmt: skip
    ours = train_sampler(dataset, 1, 0, 42)
    for epoch in range(2):
        lightning.set_epoch(epoch)
        ours.set_epoch(epoch)
        first = list(ours)
        torch.empty((), dtype=torch.int64).random_()
        assert first == list(ours) == list(lightning) and sorted(first) == dataset, (
            epoch
        )


def test_val_batches_cover_every_object_once_with_equal_batch_counts():
    for n, world, bs in ((77, 2, 2), (10, 2, 2), (243, 2, 2), (77, 1, 2), (77, 3, 4)):
        per_rank = [val_batches(n, world, r, bs) for r in range(world)]
        assert len({len(b) for b in per_rank}) == 1, (n, world, bs)
        seen = sorted(i for batches in per_rank for b in batches for i in b)
        assert seen == list(range(n)), (n, world, bs)
        assert all(0 < len(b) <= bs for batches in per_rank for b in batches)
    rank0, rank1 = val_batches(77, 2, 0, 2), val_batches(77, 2, 1, 2)
    assert len(rank0) == len(rank1) == 20 and sum(map(len, rank0)) == 39 and sum(map(len, rank1)) == 38  # fmt: skip


def test_val_batches_refuse_a_rank_with_no_batch():
    with pytest.raises(ValueError):
        val_batches(1, 2, 0, 2)
