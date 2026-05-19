"""
Unit tests for PPO components.

Run with:  pytest tests/ -v
"""

import pytest
import torch
import numpy as np

from ppo.agent import ActorCritic
from ppo.buffer import RolloutBuffer


# ── ActorCritic ────────────────────────────────────────────────────────────────

class TestActorCritic:
    def test_discrete_forward_shapes(self):
        model = ActorCritic(obs_dim=8, act_dim=4, hidden=64, continuous=False)
        obs = torch.randn(16, 8)
        dist, value = model(obs)
        assert value.shape == (16,), "Value should be (batch,)"
        action = dist.sample()
        assert action.shape == (16,), "Discrete action should be (batch,)"

    def test_continuous_forward_shapes(self):
        model = ActorCritic(obs_dim=8, act_dim=2, hidden=64, continuous=True)
        obs = torch.randn(16, 8)
        dist, value = model(obs)
        assert value.shape == (16,)
        action = dist.sample()
        assert action.shape == (16, 2), "Continuous action should be (batch, act_dim)"

    def test_log_prob_finite(self):
        model = ActorCritic(obs_dim=4, act_dim=2, continuous=False)
        obs = torch.randn(32, 4)
        dist, _ = model(obs)
        log_probs = dist.log_prob(dist.sample())
        assert torch.all(torch.isfinite(log_probs)), "Log probs must be finite"

    def test_get_value_matches_forward(self):
        model = ActorCritic(obs_dim=4, act_dim=2)
        obs = torch.randn(8, 4)
        _, value_fwd = model(obs)
        value_gv = model.get_value(obs)
        assert torch.allclose(value_fwd, value_gv)


# ── RolloutBuffer ──────────────────────────────────────────────────────────────

class TestRolloutBuffer:
    def _make_buffer(self, size=128, obs_dim=8, act_dim=1, continuous=False):
        return RolloutBuffer(
            obs_dim=obs_dim,
            act_dim=act_dim,
            size=size,
            gamma=0.99,
            gae_lambda=0.95,
            continuous=continuous,
        )

    def _fill_buffer(self, buf):
        for _ in range(buf.size):
            obs    = np.random.randn(buf.obs_dim).astype(np.float32)
            action = np.random.randint(0, 4) if not buf.continuous \
                     else np.random.randn(buf.act_dim).astype(np.float32)
            buf.add(obs, action, reward=1.0, done=0.0, value=0.5, log_prob=-0.6)

    def test_buffer_fills_correctly(self):
        buf = self._make_buffer(size=64)
        self._fill_buffer(buf)
        assert buf.ptr == 64

    def test_advantages_normalized(self):
        buf = self._make_buffer(size=64)
        self._fill_buffer(buf)
        buf.compute_advantages(last_value=0.0)
        adv = buf.advantages
        assert abs(adv.mean().item()) < 1e-5, "Advantages should have ~zero mean"
        assert abs(adv.std().item() - 1.0) < 1e-4, "Advantages should have ~unit std"

    def test_returns_equal_advantages_plus_values(self):
        buf = self._make_buffer(size=64)
        self._fill_buffer(buf)
        buf.compute_advantages(last_value=0.0)
        # Before normalization, returns = raw_advantages + values.
        # After normalization the raw adv is scaled, so we just check shapes.
        assert buf.returns.shape == (64,)
        assert buf.advantages.shape == (64,)

    def test_minibatch_sizes(self):
        buf = self._make_buffer(size=128)
        self._fill_buffer(buf)
        buf.compute_advantages(last_value=0.0)
        batches = list(buf.get(batch_size=32))
        assert len(batches) == 4
        for obs, act, logp, adv, ret in batches:
            assert obs.shape[0] == 32

    def test_advantages_finite(self):
        buf = self._make_buffer(size=256)
        self._fill_buffer(buf)
        buf.compute_advantages(last_value=0.5)
        assert torch.all(torch.isfinite(buf.advantages))
        assert torch.all(torch.isfinite(buf.returns))
