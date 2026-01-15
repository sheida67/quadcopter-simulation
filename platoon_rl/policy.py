"""Policy and value networks for PPO."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torch import nn


class MLP(nn.Module):
    """Simple MLP with two hidden layers."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class PolicyOutput:
    """Outputs from policy and value network."""

    logits: torch.Tensor
    value: torch.Tensor


class ActorCritic(nn.Module):
    """Shared backbone actor-critic network."""

    def __init__(self, obs_dim: int, num_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.policy_net = MLP(obs_dim, num_actions, hidden_dim)
        self.value_net = MLP(obs_dim, 1, hidden_dim)

    def forward(self, obs: torch.Tensor) -> PolicyOutput:
        logits = self.policy_net(obs)
        value = self.value_net(obs).squeeze(-1)
        return PolicyOutput(logits=logits, value=value)
