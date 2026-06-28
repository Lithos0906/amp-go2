"""Running mean/std normalizer for AMP observations.

We normalize before feeding the discriminator (both expert and policy samples)
so the two distributions live in roughly the same range. Updated lazily from
expert samples to avoid feedback loops with the policy.
"""

from __future__ import annotations

import torch


class RunningMeanStd:
    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-4,
                 device: str | torch.device = "cpu"):
        self.mean = torch.zeros(shape, device=device)
        self.var = torch.ones(shape, device=device)
        self.count = epsilon
        self.device = device

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        # x: (..., feature)
        x = x.reshape(-1, self.mean.shape[0])
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = x.shape[0]

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * self.count * batch_count / tot_count
        new_var = m2 / tot_count

        self.mean = new_mean
        self.var = new_var
        self.count = tot_count

    @torch.no_grad()
    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / (self.var.clamp_min(1e-6).sqrt())

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, sd: dict) -> None:
        self.mean = sd["mean"].to(self.device)
        self.var = sd["var"].to(self.device)
        self.count = sd["count"]
