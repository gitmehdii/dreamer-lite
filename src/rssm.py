"""
Recurrent State Space Model (RSSM) — core of Dreamer.

The RSSM maintains two components:
  - h_t : deterministic hidden state (GRU-based)
  - z_t : stochastic latent state (sampled from a Gaussian)

Reference: Hafner et al. "Dream to Control" (2019) https://arxiv.org/abs/1912.01603
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class RSSM(nn.Module):
    """
    Recurrent State Space Model.

    Combines a deterministic path (GRU) with a stochastic path (diagonal Gaussian)
    to model environment dynamics in a compact latent space.

    Architecture:
        Prior  : p(z_t | h_t)              — imagination, no observation
        Posterior: q(z_t | h_t, e_t)       — inference, with encoded observation
        Transition: h_t = GRU(h_{t-1}, z_{t-1}, a_{t-1})
    """

    def __init__(
        self,
        latent_dim: int = 32,
        hidden_dim: int = 256,
        action_dim: int = 4,
        embed_dim: int = 128,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        # Deterministic transition: GRU cell
        self.gru_cell = nn.GRUCell(latent_dim + action_dim, hidden_dim)

        # Prior: p(z_t | h_t)  — used during imagination
        self.prior_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 2 * latent_dim),  # mean + log_std
        )

        # Posterior: q(z_t | h_t, e_t)  — used during training
        self.posterior_net = nn.Sequential(
            nn.Linear(hidden_dim + embed_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 2 * latent_dim),
        )

    def initial_state(self, batch_size: int, device: torch.device):
        """Return zero-initialized (h, z) state."""
        h = torch.zeros(batch_size, self.hidden_dim, device=device)
        z = torch.zeros(batch_size, self.latent_dim, device=device)
        return h, z

    def _sample(self, mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick: z = mean + eps * std."""
        std = F.softplus(log_std) + 1e-4
        eps = torch.randn_like(mean)
        return mean + eps * std, std

    def observe(
        self,
        embed: torch.Tensor,      # (B, embed_dim)  — encoded observation
        action: torch.Tensor,     # (B, action_dim)
        prev_h: torch.Tensor,     # (B, hidden_dim)
        prev_z: torch.Tensor,     # (B, latent_dim)
    ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        """
        One step with an observed frame.
        Returns new (h, z) and a dict of distributions for KL loss.
        """
        # 1. Deterministic update
        gru_input = torch.cat([prev_z, action], dim=-1)
        h = self.gru_cell(gru_input, prev_h)

        # 2. Prior distribution (for KL)
        prior_params = self.prior_net(h)
        prior_mean, prior_log_std = prior_params.chunk(2, dim=-1)

        # 3. Posterior distribution (uses observation)
        post_params = self.posterior_net(torch.cat([h, embed], dim=-1))
        post_mean, post_log_std = post_params.chunk(2, dim=-1)
        z, post_std = self._sample(post_mean, post_log_std)

        dists = {
            "prior_mean": prior_mean, "prior_log_std": prior_log_std,
            "post_mean": post_mean,  "post_log_std": post_log_std,
        }
        return h, z, dists

    def imagine(
        self,
        action: torch.Tensor,
        prev_h: torch.Tensor,
        prev_z: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        One imagination step — no observation, use prior only.
        Used during latent rollouts for planning/actor training.
        """
        gru_input = torch.cat([prev_z, action], dim=-1)
        h = self.gru_cell(gru_input, prev_h)
        prior_params = self.prior_net(h)
        prior_mean, prior_log_std = prior_params.chunk(2, dim=-1)
        z, _ = self._sample(prior_mean, prior_log_std)
        return h, z

    def rollout_observe(self, embeds, actions, initial_state=None):
        """
        Full sequence rollout with observations.
        embeds : (T, B, embed_dim)
        actions: (T, B, action_dim)
        Returns h_seq, z_seq, all_dists  — each (T, B, dim)
        """
        T, B, _ = embeds.shape
        device = embeds.device
        if initial_state is None:
            h, z = self.initial_state(B, device)
        else:
            h, z = initial_state

        h_seq, z_seq, all_dists = [], [], []
        for t in range(T):
            h, z, dists = self.observe(embeds[t], actions[t], h, z)
            h_seq.append(h); z_seq.append(z); all_dists.append(dists)

        return torch.stack(h_seq), torch.stack(z_seq), all_dists

    def rollout_imagine(self, actor, initial_h, initial_z, horizon: int):
        """
        Pure imagination rollout using a policy (actor).
        Returns imagined (h, z) trajectories of length `horizon`.
        """
        h, z = initial_h, initial_z
        h_seq, z_seq = [], []
        for _ in range(horizon):
            state = torch.cat([h, z], dim=-1)
            action = actor(state)
            h, z = self.imagine(action, h, z)
            h_seq.append(h); z_seq.append(z)
        return torch.stack(h_seq), torch.stack(z_seq)
