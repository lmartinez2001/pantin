"""LoRA adapters: exact start, only adapters train, plain checkpoints remap, updates move the output."""

import torch

from src.model.lora import add_lora, is_lora_key, remap_lora_keys
from src.model.triplane import TransformerDecoder


def _decoder(seed=0):
    torch.manual_seed(seed)
    return TransformerDecoder(n_layers=2, n_heads=2, inner_dim=16)


def test_start_is_exact_and_only_adapters_train():
    dec = _decoder()
    x = torch.randn(2, 5, 16)
    before = dec(x).detach().clone()
    params = add_lora(dec.layers, rank=4, alpha=8)
    assert len(params) == 2 * 4 * 2
    assert torch.allclose(dec(x), before, atol=1e-6)
    trainable = {n for n, p in dec.named_parameters() if p.requires_grad}
    assert all(is_lora_key(n) for n in trainable if "parametrizations" in n)
    assert all(
        not p.requires_grad
        for n, p in dec.named_parameters()
        if n.endswith(".original")
    )


def test_plain_checkpoint_remaps_onto_adapted_model():
    plain = _decoder(seed=1)
    adapted = _decoder(seed=2)
    add_lora(adapted.layers, rank=4, alpha=8)
    sd = remap_lora_keys(adapted, plain.state_dict())
    result = adapted.load_state_dict(sd, strict=False)
    assert not result.unexpected_keys
    assert all(is_lora_key(k) for k in result.missing_keys)
    x = torch.randn(2, 5, 16)
    assert torch.allclose(adapted(x), plain(x), atol=1e-6)


def test_adapter_step_moves_the_output():
    dec = _decoder()
    params = add_lora(dec.layers, rank=4, alpha=8)
    x = torch.randn(2, 5, 16)
    before = dec(x).detach().clone()
    dec(x).pow(2).mean().backward()
    b_params = [p for p in params if p.shape[1] == 4]
    assert all(p.grad is not None and p.grad.abs().max() > 0 for p in b_params)
    torch.optim.SGD(params, lr=1.0).step()
    assert all(p.abs().max() > 0 for p in b_params)
    assert (dec(x) - before).abs().max() > 0
