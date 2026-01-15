"""PPO trainer implementation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from platoon_rl.config import PPOConfig
from platoon_rl.policy import ActorCritic


@dataclass
class RolloutBatch:
    """Container for rollout data."""

    obs: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor


class PPOTrainer:
    """PPO trainer with shared policy across followers."""

    def __init__(self, obs_dim: int, num_actions: int, config: PPOConfig) -> None:
        self.config = config
        self.model = ActorCritic(obs_dim, num_actions)
        self.policy_opt = torch.optim.Adam(self.model.policy_net.parameters(), lr=config.policy_lr)
        self.value_opt = torch.optim.Adam(self.model.value_net.parameters(), lr=config.value_lr)

    def act(self, obs: np.ndarray, deterministic: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample actions from the policy."""

        obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
        output = self.model(obs_tensor)
        dist = Categorical(logits=output.logits)
        if deterministic:
            actions = torch.argmax(output.logits, dim=-1)
        else:
            actions = dist.sample()
        log_probs = dist.log_prob(actions)
        return actions.numpy(), log_probs.detach().numpy(), output.value.detach().numpy()

    def update(self, batch: RolloutBatch) -> Dict[str, float]:
        """Update policy and value networks."""

        cfg = self.config
        obs = batch.obs
        actions = batch.actions
        old_log_probs = batch.log_probs
        returns = batch.returns
        advantages = batch.advantages

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        metrics: Dict[str, float] = {}
        dataset = torch.utils.data.TensorDataset(obs, actions, old_log_probs, returns, advantages)
        loader = torch.utils.data.DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)

        policy_losses = []
        value_losses = []
        entropies = []

        for _ in range(cfg.epochs):
            for obs_b, act_b, logp_b, ret_b, adv_b in loader:
                output = self.model(obs_b)
                dist = Categorical(logits=output.logits)
                logp = dist.log_prob(act_b)
                ratio = torch.exp(logp - logp_b)
                clipped = torch.clamp(ratio, 1 - cfg.clip_ratio, 1 + cfg.clip_ratio)
                policy_loss = -(torch.min(ratio * adv_b, clipped * adv_b)).mean()

                value_loss = 0.5 * (ret_b - output.value).pow(2).mean()
                entropy = dist.entropy().mean()

                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy

                self.policy_opt.zero_grad()
                self.value_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.policy_opt.step()
                self.value_opt.step()

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(entropy.item())

        metrics["policy_loss"] = float(np.mean(policy_losses))
        metrics["value_loss"] = float(np.mean(value_losses))
        metrics["entropy"] = float(np.mean(entropies))
        return metrics

    def save(self, path: str, extra: Dict[str, float] | None = None) -> None:
        """Save checkpoint."""

        payload = {
            "model": self.model.state_dict(),
            "policy_opt": self.policy_opt.state_dict(),
            "value_opt": self.value_opt.state_dict(),
            "extra": extra or {},
        }
        torch.save(payload, path)

    def load(self, path: str) -> None:
        """Load checkpoint."""

        payload = torch.load(path, map_location="cpu")
        self.model.load_state_dict(payload["model"])
        self.policy_opt.load_state_dict(payload["policy_opt"])
        self.value_opt.load_state_dict(payload["value_opt"])
