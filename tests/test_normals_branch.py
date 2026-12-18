"""The surface-normals input branch of Model (use_normals_branch)."""

import sys

import torch

import pytest

sys.path.insert(0, ".")

from src.model.model_utils import fourier_encode

CUDA = torch.cuda.is_available()


def _unit_dirs(n=200000, seed=0):
    """Returns (n, 3) unit vectors."""
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(n, 3, generator=g)
    return v / v.norm(dim=-1, keepdim=True)


def test_embedding_dims():
    """fourier_encode of a 3-vector has width 3 * 2 * bands."""
    v = torch.tensor([[0.0, 0.0, 1.0]])
    assert fourier_encode(v, 4).shape[-1] == 24  # 3 * 2 * bands


def _build_model(overrides):
    """Compose configs/config.yaml with Hydra overrides and build the Model on CUDA."""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from pathlib import Path

    from src.model.model_trainer import Model

    cfg_dir = str(Path("configs").resolve())
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="config", overrides=overrides)
    return Model(cfg).cuda()


def _fake_inputs(b=2, n=2048, seed=0):
    """Returns pc (b, n, 3) in [-1, 1] and unit normals (b, n, 3), both on CUDA."""
    g = torch.Generator().manual_seed(seed)
    pc = (torch.rand(b, n, 3, generator=g) * 2 - 1).cuda()
    normals = torch.randn(b, n, 3, generator=g)
    normals = (normals / normals.norm(dim=-1, keepdim=True)).cuda()
    return pc, normals


@pytest.mark.skipif(not CUDA, reason="needs a GPU (PVCNN CUDA ops)")
def test_branch_off_shape():
    """With the branch off the transformer input is 256 wide and normals_mlp is None."""
    model = _build_model(["use_normals_branch=false"])
    pc, _ = _fake_inputs()
    planes = model.encode_planes(pc)
    assert planes.shape == (2, 3, 448, 128, 128)
    assert model.triplane_transformer.mlp[0].in_features == 256
    assert model.normals_mlp is None


@pytest.mark.skipif(not CUDA, reason="needs a GPU (PVCNN CUDA ops)")
def test_branch_capacity_configs():
    """Every sweep config builds, with the expected embedding width."""
    for overrides, width in [
        (["normals_fourier_bands=8"], 51),
        (["normals_fourier_bands=12"], 75),
        (
            [
                "normals_fourier_bands=4",
                "normals_embed_norm=true",
            ],
            27,
        ),
    ]:
        model = _build_model(["use_normals_branch=true"] + overrides)
        first = model.normals_mlp[0]
        got = (
            first.normalized_shape[0]
            if isinstance(first, torch.nn.LayerNorm)
            else first.in_features
        )
        assert got == width, f"{overrides}: embed width {got} != {width}"
        assert model.triplane_transformer.mlp[0].in_features == 256 + 64
        pc, normals = _fake_inputs(b=1, n=512)
        assert model.encode_planes(pc, normals).shape[:3] == (1, 3, 448)


@pytest.mark.skipif(not CUDA, reason="needs a GPU (PVCNN CUDA ops)")
def test_branch_on():
    """Branch on: same plane shape, gradient reaches the MLP, scale-invariant, raises without normals."""
    # no PartField hot start: it zero-pads the input projection on the branch channels, so the
    # branch gets no gradient until the first optimizer step
    model = _build_model(["use_normals_branch=true", "partfield_init="])
    assert model.triplane_transformer.mlp[0].in_features == 256 + 64
    pc, normals = _fake_inputs()

    planes = model.encode_planes(pc, normals)
    assert planes.shape == (2, 3, 448, 128, 128)

    planes.mean().backward()
    grads = [p.grad for p in model.normals_mlp.parameters()]
    assert all(g is not None and g.abs().sum() > 0 for g in grads)

    # Scale invariance at the branch output: the ulp between normalize(n) and normalize(5n) passes
    # through sin(2^7 pi x) at 8 Fourier bands, so 1e-3, not 1e-5.
    model.zero_grad()
    with torch.no_grad():
        b1 = model._normals_planes(*model.pvcnn.cells(pc), normals)
        b2 = model._normals_planes(*model.pvcnn.cells(pc), normals * 5.0)
    assert torch.allclose(b1, b2, atol=1e-3), "branch is not unit-normalizing"

    with pytest.raises(RuntimeError):
        model.encode_planes(pc)


if __name__ == "__main__":
    test_embedding_dims()
    print("CPU tests OK (Fourier embedding dims)")
    if CUDA:
        test_branch_off_shape()
        print("branch-off OK")
        test_branch_on()
        print("branch-on OK")
        test_branch_capacity_configs()
        print("capacity configs OK")
    else:
        print("no CUDA: GPU tests skipped")
