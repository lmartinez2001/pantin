"""Bitwise checks of the 2026-10-14 audit pass, on the device that runs them (CUDA when present).

Every landed change must leave the arithmetic bit for bit (`torch.equal`); a candidate that changes bits is
reported, not adopted. Timings are printed under `-s` for the record, never asserted.
"""

import time

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from src.losses.barrier import _barrier_sdf_loss
from src.model.latent_transport import FlowTransport
from src.model.lora import add_lora
from src.model.model_utils import Fp32Sequential
from src.model.triplane import TransformerDecoder

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU arithmetic")


def _seed(s):
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def _timed(fn, device, n=10):
    """Mean seconds of fn() over n calls after one warm-up."""
    fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    _sync(device)
    return (time.perf_counter() - t0) / n


# -- landed: LoRA weights materialized once per forward (parametrize.cached) --


@pytest.mark.parametrize("device", DEVICES)
def test_lora_cached_forward_and_backward_are_bitwise(device):
    _seed(0)
    dec = TransformerDecoder(n_layers=2, n_heads=4, inner_dim=64)
    params = add_lora(
        dec.layers, rank=8, alpha=16
    )  # on the CPU, as Model.__init__ does; then the device
    dec.to(device)
    for p in params:  # a nonzero B so the adapter contributes
        torch.nn.init.normal_(p, std=0.1)
    x = torch.randn(3, 48, 64, device=device)

    def run(cached):
        dec.zero_grad(set_to_none=True)
        if cached:
            y = dec(x)
        else:  # the layers' own forward, outside the cache: the parametrization re-materializes per read
            h = x
            for layer in dec.layers:
                h = layer(h)
            y = dec.norm(h)
        y.square().sum().backward()
        return y.detach().clone(), [p.grad.clone() for p in params]

    y1, g1 = run(True)
    y2, g2 = run(False)
    assert torch.equal(y1, y2)
    assert all(torch.equal(a, b) for a, b in zip(g1, g2, strict=True))


# -- landed: the empty-voxel count clamp --


def _avg_voxelize_before(features, coords, r):
    """avg_voxelize as it was: the 1e-5 stand-in for an empty voxel's count."""
    b, c, _ = features.shape
    out = features.new_zeros(b, c + 1, r * r * r)
    coords = coords.long()
    indices = coords[:, 0] * r * r + coords[:, 1] * r + coords[:, 2]
    indices = indices.unsqueeze(dim=1).expand(-1, c + 1, -1).long()
    ones = torch.ones_like(features[:, :1])
    out.scatter_add_(index=indices, src=torch.cat([features, ones], dim=1), dim=2)
    cnt = out[:, -1:, :]
    cnt = torch.where(cnt == 0, torch.full_like(cnt, 1e-5), cnt)
    return (out[:, :-1, :] / cnt).view(b, c, r, r, r)


@pytest.mark.parametrize("device", DEVICES)
def test_voxelize_count_clamp_is_bitwise(device):
    from src.model.PVCNN.pvconv import avg_voxelize

    _seed(1)
    r = 8
    features = torch.randn(2, 6, 500, device=device)
    coords = torch.randint(0, r, (2, 3, 500), device=device).float()
    # the scatter is atomic on CUDA: compare each formula on the same accumulated sums by seeding the order
    # through one scatter, i.e. run both on identical inputs and require identical outputs
    a = avg_voxelize(features, coords, r)
    b = _avg_voxelize_before(features, coords, r)
    if (
        device == "cuda"
    ):  # atomics: equal up to summation order; the empty voxels (the change) must be exact
        empty = (b == 0).all(1)
        assert torch.equal(
            a.permute(0, 2, 3, 4, 1)[empty], b.permute(0, 2, 3, 4, 1)[empty]
        )
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-6)
    else:
        assert torch.equal(a, b)


# -- landed: the plane scatter sums fp32 under autocast --


@cuda_only
def test_plane_scatter_input_is_fp32_under_bf16_autocast(monkeypatch):
    import src.model.PVCNN.encoder_pc as ep

    cfg = OmegaConf.load("configs/pvcnn/default.yaml")
    _seed(2)
    enc = ep.TriPlanePC2Encoder(cfg, shape_min=-1, shape_length=2).cuda()
    pc = torch.rand(1, 4096, 3, device="cuda") * 2 - 1
    seen = []
    orig = ep.scatter_mean_planes

    def spy(cells, counts, c, resolution):
        seen.append((c.dtype, counts.dtype))
        return orig(cells, counts, c, resolution)

    monkeypatch.setattr(ep, "scatter_mean_planes", spy)
    cells, counts = enc.cells(pc)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        planes = enc(pc, cells, counts)
    assert seen and all(c == torch.float32 and k == torch.float32 for c, k in seen), (
        seen
    )
    assert (
        planes.dtype == torch.bfloat16
    )  # the UNet's convolutions after the scatter run under autocast


# -- landed (evaluation): one kNN graph per object --


def test_spatial_refine_with_a_shared_knn_graph_is_identical():
    from src.inference.clustering.base import knn_graph
    from src.inference.clustering.refine import spatial_coherence_refine

    rng = np.random.default_rng(3)
    pts = rng.random((4000, 3), dtype=np.float32)
    labels = (pts[:, 0] > 0.5).astype(np.int64)
    labels[rng.choice(4000, 60, replace=False)] ^= 1  # scattered fragments to dissolve
    a, _ = spatial_coherence_refine(labels, pts, k=12)
    b, _ = spatial_coherence_refine(labels, pts, k=12, edges=knn_graph(pts, k=12)[0])
    assert np.array_equal(a, b)


# -- candidate: the barrier's 7 transport calls batched into one --


def _barrier_sdf_loss_batched(barrier_head, transport, theta_lo, theta_hi, movable, unbounded, embeddings, twists, n_interior_samples, n_exterior_samples, exterior_extent, window=2.0, unbounded_margin=0.25):  # fmt: skip
    """_barrier_sdf_loss with the limits and the sampled offsets stacked on a leading axis: one transport and
    one head call. The random draws come in the reference's order; the reductions keep its order per offset."""
    bounded = movable & ~unbounded

    def masked_mean(values, mask):
        values = torch.where(mask, values, torch.zeros_like(values))
        return values.sum() / mask.to(values.dtype).sum().clamp_min(1.0)

    def signed_distance(offset):
        return torch.maximum(theta_lo - offset, offset - theta_hi)

    offsets = []
    for _ in range(n_interior_samples):
        u = torch.rand_like(theta_lo)
        offsets.append(theta_lo + u * (theta_hi - theta_lo))
    for _ in range(n_exterior_samples):
        u = torch.rand_like(theta_lo) * exterior_extent
        side = torch.rand_like(theta_lo) < 0.5
        offsets.append(torch.where(side, theta_hi + u, theta_lo - u))
    offsets = [torch.zeros_like(theta_lo)] + [torch.where(unbounded, (2 * torch.rand_like(o) - 1) * window, o) for o in offsets]  # fmt: skip
    stack = torch.stack([theta_lo, theta_hi] + offsets).detach()  # (K, ..., 1)
    K = stack.shape[0]
    b = barrier_head(
        transport(
            embeddings.expand(K, *embeddings.shape),
            twists.expand(K, *twists.shape),
            stack,
        )
    )  # (K, ..., 1)
    loss_bnd = masked_mean(b[0] ** 2 + b[1] ** 2, bounded)
    loss_sdf = embeddings.new_zeros(())
    for k in range(2, K):
        residual = torch.where(unbounded, F.relu(b[k] + unbounded_margin), b[k] - signed_distance(stack[k]).detach())  # fmt: skip
        loss_sdf = loss_sdf + masked_mean(residual**2, movable)
    return loss_bnd, loss_sdf / float(K - 2)


def _barrier_inputs(device, rows, D=128, seed=4):
    _seed(seed)
    transport = FlowTransport(
        latent_dim=D, hidden_dim=128, n_steps=8, velocity_bound=10.0
    ).to(device)
    head = Fp32Sequential(
        torch.nn.Linear(D, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)
    ).to(device)
    emb = torch.randn(*rows, D, device=device, requires_grad=True)
    tw = torch.randn(*rows, 6, device=device, requires_grad=True)
    lo = -torch.rand(*rows, 1, device=device)
    hi = torch.rand(*rows, 1, device=device)
    movable = torch.rand(*rows, 1, device=device) < 0.8
    unbounded = movable & (torch.rand(*rows, 1, device=device) < 0.1)
    hi = torch.where(unbounded, lo + 2.0, hi)
    return transport, head, (lo, hi, movable, unbounded, emb, tw)


def _run_barrier(fn, transport, head, args, seed):
    for m in (transport, head):
        m.zero_grad(set_to_none=True)
    emb, tw = args[4], args[5]
    emb.grad = tw.grad = None
    _seed(seed)
    bnd, sdf = fn(head, transport, *args, 2, 2, 0.5)
    (bnd + sdf).backward()
    grads = [p.grad.clone() for p in list(transport.parameters()) + list(head.parameters())] + [emb.grad.clone(), tw.grad.clone()]  # fmt: skip
    return bnd.detach().clone(), sdf.detach().clone(), grads


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows", [(2, 8192), (48,)], ids=["per_point", "pooled"])
def test_batched_barrier_candidate(device, rows, capsys):
    """Same values up to rounding; prints whether the batch is bitwise (forward, backward) and the speed."""
    for tf32 in [False, True] if device == "cuda" else [False]:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        transport, head, args = _barrier_inputs(device, rows)
        ref = _run_barrier(_barrier_sdf_loss, transport, head, args, 7)
        cand = _run_barrier(_barrier_sdf_loss_batched, transport, head, args, 7)
        assert torch.allclose(ref[0], cand[0], rtol=1e-4, atol=1e-6) and torch.allclose(ref[1], cand[1], rtol=1e-4, atol=1e-6)  # fmt: skip
        fwd_bits = torch.equal(ref[0], cand[0]) and torch.equal(ref[1], cand[1])
        bwd_bits = all(torch.equal(a, b) for a, b in zip(ref[2], cand[2], strict=True))
        worst = max(float((a - b).abs().max() / a.abs().max().clamp_min(1e-30)) for a, b in zip(ref[2], cand[2], strict=True))  # fmt: skip
        t_ref = _timed(
            lambda: _run_barrier(_barrier_sdf_loss, transport, head, args, 7),
            device,
            n=5,
        )
        t_cand = _timed(
            lambda: _run_barrier(_barrier_sdf_loss_batched, transport, head, args, 7),
            device,
            n=5,
        )
        with capsys.disabled():
            print(f"\n[barrier batch] {device} rows={rows} tf32={tf32}: forward bitwise={fwd_bits} backward bitwise={bwd_bits} (worst rel grad diff {worst:.2e}); fwd+bwd {t_ref * 1e3:.1f} -> {t_cand * 1e3:.1f} ms")  # fmt: skip
    torch.backends.cuda.matmul.allow_tf32 = False


# -- candidate: fused AdamW --


@cuda_only
def test_fused_adamw_bits(capsys):
    _seed(5)
    shapes = [(1024, 448), (448,), (448, 448), (64, 448)]
    sets = [
        [torch.randn(*s, device="cuda", requires_grad=True) for s in shapes]
        for _ in range(2)
    ]
    for a, b in zip(*sets, strict=True):
        b.data.copy_(a.data)
    opts = [torch.optim.AdamW(sets[0], lr=5e-5, weight_decay=0.01), torch.optim.AdamW(sets[1], lr=5e-5, weight_decay=0.01, fused=True)]  # fmt: skip
    equal = True
    for step in range(3):
        g = [torch.randn(*s, device="cuda") for s in shapes]
        for params, opt in zip(sets, opts, strict=True):
            for p, gi in zip(params, g, strict=True):
                p.grad = gi.clone()
            opt.step()
        equal &= all(torch.equal(a, b) for a, b in zip(*sets, strict=True))
    worst = max(float((a - b).abs().max()) for a, b in zip(*sets, strict=True))
    with capsys.disabled():
        print(f"\n[fused AdamW] 3 steps bitwise={equal} (max abs diff {worst:.2e})")
    assert all(
        torch.allclose(a, b, rtol=1e-5, atol=1e-7) for a, b in zip(*sets, strict=True)
    )


# -- landed: the cosine_at forward scheduled by cloud row --


@cuda_only
@pytest.mark.parametrize("J,dup", [(257, False), (1025, False), (257, True)])
def test_cosine_at_row_schedule_is_bitwise_the_dense_product(J, dup):
    from src.losses.cosine_gather import cosine_at, cosine_at_dense

    _seed(6)
    B, M, N, C = 2, 256, 20000, 416
    rows = F.normalize(torch.randn(B, M, C, device="cuda"), dim=-1).requires_grad_()
    cloud = F.normalize(torch.randn(B, N, C, device="cuda"), dim=-1).requires_grad_()
    cols = torch.randint(0, 50 if dup else N, (B, M, J), device="cuda")
    g = torch.randn(B, M, J, device="cuda")
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        ref = cosine_at_dense(rows, cloud, cols)
        g_ref = torch.autograd.grad(ref, (rows, cloud), g)
        out = cosine_at(rows, cloud, cols)
        g_out = torch.autograd.grad(out, (rows, cloud), g)
        again = cosine_at(rows, cloud, cols)
        g_again = torch.autograd.grad(again, (rows, cloud), g)
    finally:
        torch.use_deterministic_algorithms(False)
    assert torch.equal(out, ref) and torch.equal(out, again)
    assert all(torch.equal(a, b) for a, b in zip(g_out, g_ref, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(g_out, g_again, strict=True))
