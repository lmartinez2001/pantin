"""Model._encode_inputs: the sparse encode subset behind `encode_points`."""

import types

import torch

from src.model.model_trainer import Model

B, N = 3, 5000


def model(n_enc, training=True):
    """A stub carrying only what _encode_inputs reads."""
    m = types.SimpleNamespace(encode_points=n_enc, training=training)
    m._encode_inputs = types.MethodType(Model._encode_inputs, m)
    return m


def batch():
    return {"pc": torch.randn(B, N, 3), "normals": torch.randn(B, N, 3)}


def inputs(m, b):
    return m._encode_inputs(b["pc"], b["normals"])


def test_sparse_subset_keeps_point_normal_alignment():
    b = batch()
    pc, nrm = inputs(model(512), b)  # (B, 512, 3), (B, 512, 3)
    assert pc.shape == (B, 512, 3) and nrm.shape == (B, 512, 3)
    for i in range(B):
        hit = (pc[i][:, None, :] == b["pc"][i][None, :, :]).all(-1)  # (512, N)
        assert hit.any(-1).all(), "an encoded point is not a point of that sample"
        assert torch.equal(nrm[i], b["normals"][i][hit.float().argmax(-1)])


def test_subset_is_resampled_per_call_and_per_sample():
    b = batch()
    a, _ = inputs(model(512), b)
    c, _ = inputs(model(512), b)
    assert not torch.allclose(a, c), "subset is not resampled per step"
    assert not torch.allclose(a[0], a[1]), "same subset reused across batch elements"


def test_eval_mode_zero_and_oversize_pass_the_cloud_through():
    b = batch()
    for m in (model(512, training=False), model(0), model(999999)):
        p, n = inputs(m, b)
        assert p is b["pc"] and n is b["normals"]


def test_missing_normals_stay_none():
    p, n = model(256)._encode_inputs(batch()["pc"], None)
    assert p.shape == (B, 256, 3) and n is None
