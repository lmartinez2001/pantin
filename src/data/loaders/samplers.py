"""Per-rank samplers. Train: the DistributedSampler Lightning injected under DDPStrategy (same seed, shuffle,
padding), built here at every world size so the trainer can run with use_distributed_sampler=False and so one
rank keeps the seeded, set_epoch-driven order (a RandomSampler reseeds from the global torch RNG at every
iter(), which the val loaders also consume, and is not restored by a resume). Validation: every object once over
the ranks, split into the same number of batches on each rank, because DDP broadcasts the module buffers on every
forward and a rank with one batch fewer would leave the others waiting.
"""

import numpy as np
from torch.utils.data import DistributedSampler


def train_sampler(dataset, world_size, rank, seed):
    """Lightning's injected sampler, verbatim: shuffle, seed from seed_everything, drop_last False (pads to a
    multiple of world_size by repeating the first indices). set_epoch is called by Lightning's fit loop."""
    return DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=seed
    )


def val_batches(n, world_size, rank, batch_size):
    """This rank's batches of indices (lists) over range(n): object i goes to rank i % world_size, each rank's
    share is cut into the same number of batches, so no object is repeated and the ranks stay in step."""
    shares = [list(range(r, n, world_size)) for r in range(world_size)]
    n_batches = -(-len(shares[0]) // batch_size)  # ceil
    if min(len(s) for s in shares) < n_batches:
        raise ValueError(f"{n} objects over {world_size} ranks at batch size {batch_size}: a rank would run an empty batch")  # fmt: skip
    return [b.tolist() for b in np.array_split(shares[rank], n_batches)]
