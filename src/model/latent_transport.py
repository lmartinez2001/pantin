"""Latent transport z(u) = Transport(z0, xi, u), z(0) = z0, with xi the predicted 6D twist and u the
flow coordinate (theta' - theta_0) / s_k: the barrier's articulation flow dz/du = f_phi(z(u), xi).
linear=True is the ablation without a velocity field: z(u) = z0 + u W xi."""

import torch
import torch.nn as nn

from src.model.model_utils import Fp32Sequential


class FlowTransport(nn.Module):
    """Articulation flow `dz/du = f_phi(z, xi)` integrated by fixed-step fp32 RK4 over `[0, u]`.

    Uses standard random initialization (zero-init stalls hidden layers) and optional elementwise
    velocity bounding `b * tanh(v / b)` when `velocity_bound > 0`.
    """

    def __init__(
        self, latent_dim, twist_dim=6, hidden_dim=128, n_steps=8, velocity_bound=0.0, linear=False
    ):  # fmt: skip
        super().__init__()
        self.n_steps = n_steps
        self.velocity_bound = velocity_bound
        self.linear = linear
        if linear:  # ablation: z(u) = z0 + u W xi, a straight path whose direction is linear in the twist
            self.tangent = Fp32Sequential(nn.Linear(twist_dim, latent_dim))
        else:
            self.velocity_field = Fp32Sequential(
                nn.Linear(latent_dim + twist_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, latent_dim),
            )

    def velocity(self, z, xi):
        """z (..., D), xi (..., 6) -> dz/du (..., D)."""
        v = (
            self.tangent(xi)
            if self.linear
            else self.velocity_field(torch.cat([z, xi], dim=-1))
        )
        if self.velocity_bound > 0:
            v = self.velocity_bound * torch.tanh(v / self.velocity_bound)
        return v

    def forward(self, z0, xi, u):
        """z0 (..., D), xi (..., 6), u (..., 1) -> z(u) (..., D); per-element step h = u / n_steps."""
        z = z0.float()
        xi = xi.float()
        if self.linear:
            return z + u * self.velocity(z, xi)
        h = u / float(self.n_steps)
        for _ in range(self.n_steps):
            k1 = self.velocity(z, xi)
            k2 = self.velocity(z + 0.5 * h * k1, xi)
            k3 = self.velocity(z + 0.5 * h * k2, xi)
            k4 = self.velocity(z + h * k3, xi)
            z = z + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return z
