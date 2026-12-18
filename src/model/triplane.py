"""PartField's triplane transformer, after OpenLRM (3DTopia/OpenLRM, modeling_lrm.py, Apache 2.0)."""

import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize


class BasicBlock(nn.Module):
    """Pre-norm self-attention + MLP block (PF-LRM style)."""

    def __init__(
        self,
        inner_dim: int,
        n_heads: int,
        eps: float,
        attn_drop: float = 0.0,
        attn_bias: bool = False,
        mlp_ratio: float = 4.0,
        mlp_drop: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(inner_dim, eps=eps)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=inner_dim,
            num_heads=n_heads,
            dropout=attn_drop,
            bias=attn_bias,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(inner_dim, eps=eps)
        self.mlp = nn.Sequential(
            nn.Linear(inner_dim, int(inner_dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(mlp_drop),
            nn.Linear(int(inner_dim * mlp_ratio), inner_dim),
            nn.Dropout(mlp_drop),
        )

    def forward(self, x):
        """x (N, L, D) -> (N, L, D)."""
        before_sa = self.norm1(x)
        x = x + self.self_attn(before_sa, before_sa, before_sa, need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerDecoder(nn.Module):
    """Stack of BasicBlocks with a final LayerNorm."""

    def __init__(self, n_layers: int, n_heads: int, inner_dim: int, eps: float = 1e-6):
        super().__init__()
        self.layers = nn.ModuleList(
            [BasicBlock(inner_dim, n_heads=n_heads, eps=eps) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(inner_dim, eps=eps)

    def forward(self, x: torch.Tensor):
        """x (N, L, D) -> (N, L, D)."""
        # a LoRA-adapted weight (a parametrization) is materialized once per forward, not at each of the
        # attention module's reads of it
        with parametrize.cached():
            for layer in self.layers:
                x = layer(x)
        return self.norm(x)


class TriplaneTransformer(nn.Module):
    """Refine encoder triplanes with self-attention over all three planes' tokens.

    Input (N, 3, input_dim, high_res, high_res); output (N, 3, triplane_dim,
    high_res, high_res). Each plane is conv-downsampled x4 to low_res, the
    3 * low_res^2 tokens go through the transformer, the result is upsampled x4
    and added to a per-pixel MLP of the input. high_res must equal 4 * low_res.
    """

    def __init__(
        self,
        input_dim: int,
        transformer_dim: int,
        transformer_layers: int,
        transformer_heads: int,
        triplane_low_res: int,
        triplane_high_res: int,
        triplane_dim: int,
        mlp_hidden: int = 512,
    ):
        super().__init__()
        self.triplane_low_res = triplane_low_res
        self.triplane_high_res = triplane_high_res
        self.triplane_dim = triplane_dim

        self.pos_embed = nn.Parameter(
            torch.randn(1, 3 * triplane_low_res**2, transformer_dim)
            * (1.0 / transformer_dim) ** 0.5
        )
        self.transformer = TransformerDecoder(
            n_layers=transformer_layers,
            n_heads=transformer_heads,
            inner_dim=transformer_dim,
        )
        self.downsampler = nn.Sequential(
            nn.Conv2d(input_dim, transformer_dim, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(
                transformer_dim, transformer_dim, kernel_size=3, stride=1, padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.upsampler = nn.ConvTranspose2d(
            transformer_dim, triplane_dim, kernel_size=4, stride=4, padding=0
        )
        # mlp_hidden is decoupled from triplane_dim so PartField's hidden weights still load.
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, triplane_dim),
        )

    def forward_transformer(self, triplanes):
        """triplanes (N, 3, D, low_res, low_res) -> tokens (N, 3 * low_res^2, D)."""
        N = triplanes.shape[0]
        tokens = torch.einsum("nidhw->nihwd", triplanes).reshape(
            N, self.pos_embed.shape[1], -1
        )
        return self.transformer(self.pos_embed + tokens)

    def reshape_downsample(self, triplanes):
        """(N, 3, input_dim, H, W) -> (N, 3, transformer_dim, H/4, W/4), H = high_res."""
        N = triplanes.shape[0]
        H = W = self.triplane_high_res
        x = triplanes.view(N, 3, -1, H, W)
        x = torch.einsum("nidhw->indhw", x).contiguous().view(3 * N, -1, H, W)
        x = self.downsampler(x)
        x = x.view(3, N, *x.shape[-3:])
        return torch.einsum("indhw->nidhw", x).contiguous()

    def reshape_upsample(self, tokens):
        """tokens (N, 3 * H * W, D) -> planes (N, 3, triplane_dim, 4H, 4W), H = low_res."""
        N = tokens.shape[0]
        H = W = self.triplane_low_res
        x = tokens.view(N, 3, H, W, -1)
        x = torch.einsum("nihwd->indhw", x).contiguous().view(3 * N, -1, H, W)
        x = self.upsampler(x)
        x = x.view(3, N, *x.shape[-3:])
        return torch.einsum("indhw->nidhw", x).contiguous()

    def forward(self, triplanes):
        tokens = self.forward_transformer(self.reshape_downsample(triplanes))
        residual = self.reshape_upsample(tokens)
        planes = self.mlp(
            triplanes.permute(0, 1, 3, 4, 2).contiguous()
        )  # (N, 3, H, W, D')
        return planes.permute(0, 1, 4, 2, 3).contiguous() + residual
