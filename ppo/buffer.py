"""
Rollout buffer with Generalized Advantage Estimation (GAE).

Stores trajectories collected from the environment and computes
advantages using GAE-Lambda (Schulman et al., 2016).
"""

from dataclasses import dataclass, field
from typing import List
import torch


@dataclass
class RolloutBuffer:
    """
    Fixed-size buffer for on-policy PPO rollouts.

    All tensors are pre-allocated; `ptr` tracks the current insert position.
    Call `compute_advantages()` after a full rollout, then `get()` to
    retrieve mini-batches for the update phase.
    """

    obs_dim: int
    act_dim: int
    size: int
    gamma: float = 0.99
    gae_lambda: float = 0.95
    continuous: bool = False
    device: str = "cpu"

    def __post_init__(self):
        self.reset()

    def reset(self):
        self.obs      = torch.zeros(self.size, self.obs_dim, device=self.device)
        self.actions  = torch.zeros(self.size, self.act_dim if self.continuous else 1,
                                    device=self.device)
        self.rewards  = torch.zeros(self.size, device=self.device)
        self.dones    = torch.zeros(self.size, device=self.device)
        self.values   = torch.zeros(self.size, device=self.device)
        self.log_probs = torch.zeros(self.size, device=self.device)
        self.advantages = torch.zeros(self.size, device=self.device)
        self.returns  = torch.zeros(self.size, device=self.device)
        self.ptr      = 0

    def add(self, obs, action, reward, done, value, log_prob):
        self.obs[self.ptr]       = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        self.actions[self.ptr]   = torch.as_tensor(action, dtype=torch.float32,
                                                    device=self.device).unsqueeze(-1) \
                                   if not self.continuous else \
                                   torch.as_tensor(action, dtype=torch.float32, device=self.device)
        self.rewards[self.ptr]   = reward
        self.dones[self.ptr]     = done
        self.values[self.ptr]    = value
        self.log_probs[self.ptr] = log_prob
        self.ptr += 1

    def compute_advantages(self, last_value: float):
        """
        Compute GAE advantages and discounted returns.

        last_value: V(s_T) bootstrap value from the final state.
        """
        last_value = torch.tensor(last_value, dtype=torch.float32, device=self.device)
        gae = 0.0

        for t in reversed(range(self.size)):
            next_value = last_value if t == self.size - 1 else self.values[t + 1]
            next_done  = 0.0 if t == self.size - 1 else self.dones[t + 1]

            delta = self.rewards[t] + self.gamma * next_value * (1 - next_done) - self.values[t]
            gae   = delta + self.gamma * self.gae_lambda * (1 - next_done) * gae

            self.advantages[t] = gae

        self.returns = self.advantages + self.values

        # Normalize advantages (stabilizes training)
        self.advantages = (self.advantages - self.advantages.mean()) / \
                          (self.advantages.std() + 1e-8)

    def get(self, batch_size: int):
        """Yield random mini-batches for the PPO update phase."""
        assert self.ptr == self.size, "Buffer must be full before calling get()"
        indices = torch.randperm(self.size, device=self.device)

        for start in range(0, self.size, batch_size):
            idx = indices[start : start + batch_size]
            actions = self.actions[idx].squeeze(-1) if not self.continuous \
                      else self.actions[idx]
            yield (
                self.obs[idx],
                actions,
                self.log_probs[idx],
                self.advantages[idx],
                self.returns[idx],
            )
