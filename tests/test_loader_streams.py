"""Random streams of the loader: a val sample is a function of (seed, idx) alone; every train worker of every
rank draws from its own numpy stream (dataloader_worker_init), the same one again under the same torch seed."""

from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.loaders.base import URDFDataset
from src.model.model_trainer import dataloader_worker_init


class Draws(Dataset):
    """Returns the worker's first numpy draw, so a batch shows which stream served each sample."""

    rng = np.random.default_rng(0)

    def __len__(self):
        return 4

    def __getitem__(self, idx):
        return torch.tensor(self.rng.random())


def draws(rank, seed=7):
    torch.manual_seed(seed)
    loader = DataLoader(Draws(), batch_size=1, num_workers=2, worker_init_fn=partial(dataloader_worker_init, rank=rank),  # fmt: skip
                        multiprocessing_context="forkserver")  # fmt: skip
    return torch.cat([b for b in loader]).tolist()


def test_train_streams_differ_per_worker_and_rank_and_repeat_under_one_seed():
    a = draws(rank=0)
    assert len(set(a)) == 4, a  # two workers, two draws each: four distinct values
    assert draws(rank=0) == a  # the same torch seed gives the same worker streams
    assert not set(draws(rank=1)) & set(a)  # the other rank's workers draw elsewhere


def test_val_draw_is_a_function_of_seed_and_index():
    """__getitem__ on a val split reseeds rng([seed, idx]) before loading, whatever was drawn before."""
    ds = object.__new__(URDFDataset)
    ds.is_train, ds.seed = False, 42
    seen = []
    ds._load_sample = lambda idx: seen.append(ds.rng.random())
    ds[3]
    ds.rng.random()  # another draw in between
    ds[5]
    ds[3]
    assert seen[0] == seen[2] != seen[1]
    assert seen[0] == np.random.default_rng([42, 3]).random()
