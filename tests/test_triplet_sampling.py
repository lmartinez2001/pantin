"""URDFDataset._sample_articulation_triplet, the vectorized triplet sampler: exclusions, one positive
per anchor, uniformity over valid parts and within parts, part-balanced negatives, independent slots."""

import sys

import numpy as np
import pytest
import torch

from src.data.loaders.base import URDFDataset


def make_ds(part_sizes, n_anchor=256, n_neg=32, seed=0):
    """A bare dataset plus a shuffled cloud whose parts have the given sizes.

    Returns ds, points (N, 3) float32 with points[i] == (i, i, i) so an index
    is recoverable from a returned point, and part_ids (N,) long.
    """
    ds = object.__new__(URDFDataset)
    ds.rng = np.random.default_rng(seed)
    ds.n_art_anchor = n_anchor
    ds.n_neg_pairs = n_neg
    part_ids = np.concatenate(
        [np.full(n, p, dtype=np.int64) for p, n in enumerate(part_sizes)]
    )
    # Shuffled so the sampler cannot rely on contiguous parts.
    perm = np.random.default_rng(1234).permutation(part_ids.size)
    part_ids = part_ids[perm]
    points = np.stack([np.arange(part_ids.size, dtype=np.float32)] * 3, axis=1)
    return ds, points, part_ids


def sample(ds, points, part_ids):
    """The index sampler's draw as (anchor (A, 3), positive (A, 1, 3), negative (A, K, 3),
    anchor part (A,), negative part (A, K)) tensors."""
    a, p, n = (t.numpy() for t in ds._sample_articulation_triplet(part_ids, "u"))
    return tuple(
        torch.from_numpy(x)
        for x in (points[a], points[p], points[n], part_ids[a], part_ids[n])
    )


def idx_of(points_out):
    """Point indices (...,) long recovered from encoded coordinates (..., 3)."""
    return points_out[..., 0].astype(np.int64)


def assert_uniform(counts, label, sigmas=5.0):
    """Each category within `sigmas` of the multinomial-uniform expectation."""
    counts = np.asarray(counts, dtype=np.float64)
    n, k = counts.sum(), counts.size
    exp = n / k
    sd = np.sqrt(n * (1.0 / k) * (1 - 1.0 / k))
    worst = np.abs(counts - exp).max() / sd
    assert worst < sigmas, (
        f"{label}: not uniform, worst category is {worst:.1f} sigma "
        f"(counts={counts.astype(int)}, expected {exp:.1f})"
    )


def test_shapes_and_dtypes():
    """Anchors (A, 3), one positive (A, 1, 3), negatives (A, K, 3) float32; part ids int64."""
    ds, points, part_ids = make_ds([50, 30, 20], n_anchor=64, n_neg=16)
    a, p, n, apid, npid = sample(ds, points, part_ids)
    assert a.shape == (64, 3) and a.dtype.__str__() == "torch.float32"
    assert p.shape == (64, 1, 3) and n.shape == (64, 16, 3)
    assert apid.shape == (64,) and apid.dtype.__str__() == "torch.int64"
    assert npid.shape == (64, 16) and npid.dtype.__str__() == "torch.int64"


def test_anchor_excluded_from_its_own_positives():
    """The anchor is never its own positive, and every positive is on its part."""
    ds, points, part_ids = make_ds([40, 25, 15], n_anchor=400, n_neg=8)
    a, p, _, apid, _ = sample(ds, points, part_ids)
    ai, pi = idx_of(a.numpy()), idx_of(p.numpy())
    assert not (pi == ai[:, None]).any(), "anchor appeared among its positives"
    assert (part_ids[pi] == apid.numpy()[:, None]).all()


def test_anchor_part_excluded_from_negatives():
    """No negative comes from the anchor's own part, and npid matches the points."""
    ds, points, part_ids = make_ds([40, 25, 15, 10], n_anchor=400, n_neg=32)
    _, _, n, apid, npid = sample(ds, points, part_ids)
    assert not (npid.numpy() == apid.numpy()[:, None]).any(), (
        "a negative came from the anchor's own part"
    )
    assert (part_ids[idx_of(n.numpy())] == npid.numpy()).all()


def test_anchor_parts_uniform_over_valid_parts_only():
    """A single-point part is never an anchor part but is still a legal negative part."""
    ds, points, part_ids = make_ds([40, 30, 20, 1], n_anchor=4000, n_neg=8)
    _, _, _, apid, npid = sample(ds, points, part_ids)
    ap = apid.numpy()
    assert (ap != 3).all(), "a single-point part was used as an anchor"
    assert_uniform(np.bincount(ap, minlength=3)[:3], "anchor part")
    assert 3 in np.unique(npid.numpy()), "the small part should still be a negative"


def test_balanced_negatives_are_part_uniform_not_size_weighted():
    """Negative parts are drawn uniformly regardless of size."""
    ds, points, part_ids = make_ds([400, 100, 10], n_anchor=2000, n_neg=32)
    _, _, _, apid, npid = sample(ds, points, part_ids)
    # Anchors on part 0, so the candidate negative parts are 1 and 2.
    sel = apid.numpy() == 0
    counts = np.bincount(npid.numpy()[sel].ravel(), minlength=3)[[1, 2]]
    assert_uniform(counts, "balanced negative part")


def test_points_within_a_part_are_uniform():
    """Anchor points are uniform over the whole part, none starved."""
    ds, points, part_ids = make_ds([12, 40, 40], n_anchor=6000, n_neg=8)
    a, _, _, apid, _ = sample(ds, points, part_ids)
    ai = idx_of(a.numpy())
    within = ai[apid.numpy() == 0]
    part0 = np.sort(np.flatnonzero(part_ids == 0))
    assert np.isin(within, part0).all(), "anchor point outside its own part"
    assert_uniform(
        np.bincount(np.searchsorted(part0, within), minlength=part0.size),
        "anchor point within part 0",
    )


def test_negative_slots_are_independent():
    """No draw is reused across negative slots or across anchors."""
    ds, points, part_ids = make_ds([60, 60, 60], n_anchor=500, n_neg=64)
    _, _, n, _, _ = sample(ds, points, part_ids)
    ni = idx_of(n.numpy())
    assert not (ni[:, 0] == ni[:, 1]).all()
    # 64 draws from ~120 candidates should give many distinct points per row.
    distinct = np.array([len(np.unique(r)) for r in ni])
    assert distinct.mean() > 30, f"rows are degenerate, mean distinct {distinct.mean()}"
    assert len(np.unique(ni[:, 0])) > 20


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
