"""LoRA on the triplane transformer blocks, as weight parametrizations.

Each adapted 2-D weight W (out, in) reads W + (alpha / rank) * B @ A with
A (rank, in) random and B (out, rank) zero, so the adapted model starts at
the pretrained one exactly. The base weights are frozen; only A, B train.
Parametrizations keep the modules' forward code untouched (nn.MultiheadAttention
reads its in_proj_weight through the parametrization), and the base weight
lives at `<module>.parametrizations.<name>.original` in the state dict, which
`remap_lora_keys` maps a plain checkpoint onto.
"""

import math

import torch
import torch.nn as nn
from torch.nn.utils import parametrize


class LoRA(nn.Module):
    def __init__(self, out_features, in_features, rank, alpha):
        super().__init__()
        self.A = nn.Parameter(torch.empty(rank, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = float(alpha) / float(rank)

    def forward(self, weight):  # (out, in) -> (out, in)
        return weight + self.scale * (self.B @ self.A)


def block_targets(block):
    """(module, weight name) pairs of one BasicBlock: attention in/out projections, MLP."""
    return [
        (block.self_attn, "in_proj_weight"),
        (block.self_attn.out_proj, "weight"),
        (block.mlp[0], "weight"),
        (block.mlp[3], "weight"),
    ]


def add_lora(blocks, rank, alpha):
    """Attach adapters to every block's targets; freezes the base weights. Returns the adapter params."""
    params = []
    for block in blocks:
        for module, name in block_targets(block):
            weight = getattr(module, name)
            adapter = LoRA(weight.shape[0], weight.shape[1], rank, alpha)
            parametrize.register_parametrization(module, name, adapter, unsafe=True)
            module.parametrizations[name].original.requires_grad_(False)
            params += [adapter.A, adapter.B]
    return params


def is_lora_key(key):
    return ".parametrizations." in key and key.rsplit(".", 1)[-1] in ("A", "B")


def remap_lora_keys(model, state_dict):
    """Rename `<m>.<w>` of a plain checkpoint to `<m>.parametrizations.<w>.original` in place."""
    for prefix, module in model.named_modules():
        if not parametrize.is_parametrized(module):
            continue
        for name in module.parametrizations:
            old = f"{prefix}.{name}" if prefix else name
            if old in state_dict:
                state_dict[
                    f"{old.rsplit('.', 1)[0]}.parametrizations.{name}.original"
                ] = state_dict.pop(old)
    return state_dict
