"""Small MLP discriminator for AMP-style imitation reward.

Input is the concatenation [s, s'] of two consecutive AMP observations. Output is
a scalar logit. Reward style follows the original AMP paper (Peng et al. 2021):

    r_amp = max(0, 1 - 0.25 * (D(s, s') - 1) ** 2)

The discriminator is trained with a least-squares GAN objective plus an R1
gradient penalty on expert samples.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import autograd


class AMPDiscriminator(nn.Module):
    def __init__(self, input_dim: int, hidden_dims=(512, 256), device: str | torch.device = "cpu"):
        super().__init__()
        self.input_dim = input_dim  # = 2 * amp_obs_dim
        self.device = device
        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            in_dim = h
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim, 1)
        self.to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(x))

    def predict_reward(self, s: torch.Tensor, s_next: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            d = self.forward(torch.cat([s, s_next], dim=-1))
            reward = torch.clamp(1.0 - 0.25 * (d - 1.0).pow(2), min=0.0)
        return reward.squeeze(-1)

    def compute_grad_penalty(self, expert_state: torch.Tensor, expert_next_state: torch.Tensor,
                             lambda_: float = 10.0) -> torch.Tensor:
        expert = torch.cat([expert_state, expert_next_state], dim=-1)
        expert.requires_grad_(True)
        disc = self.head(self.trunk(expert))
        ones = torch.ones_like(disc)
        grad = autograd.grad(disc, expert, grad_outputs=ones, create_graph=True, retain_graph=True,
                             only_inputs=True)[0]
        return lambda_ * grad.norm(2, dim=1).pow(2).mean()
