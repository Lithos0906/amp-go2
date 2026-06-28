"""Ring buffer for policy (s, s_next) AMP transitions.

We collect transitions across rollouts so the discriminator update sees a
diversity of policy behaviors (not just the last 24 steps). Stores both AMP
observations in CPU/GPU memory; capacity is configurable.
"""

from __future__ import annotations

import torch


class AMPReplayBuffer:
    def __init__(self, obs_dim: int, capacity: int, device: str | torch.device):
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.device = device
        self.s = torch.zeros(capacity, obs_dim, device=device)
        self.s_next = torch.zeros(capacity, obs_dim, device=device)
        self.pos = 0
        self.size = 0

    def insert(self, s: torch.Tensor, s_next: torch.Tensor) -> None:
        # flatten over env / time dims
        s = s.reshape(-1, self.obs_dim).detach()
        s_next = s_next.reshape(-1, self.obs_dim).detach()
        n = s.shape[0]
        if n >= self.capacity:
            self.s.copy_(s[-self.capacity:])
            self.s_next.copy_(s_next[-self.capacity:])
            self.pos = 0
            self.size = self.capacity
            return
        end = self.pos + n
        if end <= self.capacity:
            self.s[self.pos:end] = s
            self.s_next[self.pos:end] = s_next
        else:
            first = self.capacity - self.pos
            self.s[self.pos:] = s[:first]
            self.s_next[self.pos:] = s_next[:first]
            self.s[: end - self.capacity] = s[first:]
            self.s_next[: end - self.capacity] = s_next[first:]
        self.pos = end % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.size == 0:
            raise RuntimeError("AMPReplayBuffer is empty")
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.s[idx], self.s_next[idx]
