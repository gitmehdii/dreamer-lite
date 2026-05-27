"""
DreamerV2 world model loss.

Three terms:
  1. Reconstruction loss  — image + reward + continue
  2. KL divergence        — posterior vs prior  (with free bits)
  3. Actor-critic losses  — trained on imagined trajectories

Reference: Hafner et al. "Mastering Atari with Discrete World Models" (2020)
           https://arxiv.org/abs/2010.02193
"""

import torch
import torch.nn.functional as F
from typing import List, Dict


def kl_divergence_loss(
    post_mean: torch.Tensor,
    post_log_std: torch.Tensor,
    prior_mean: torch.Tensor,
    prior_log_std: torch.Tensor,
    free_bits: float = 1.0,
) -> torch.Tensor:
    """
    Analytically compute KL(posterior || prior) for diagonal Gaussians.

    free_bits: minimum KL per dimension — prevents posterior collapse.
    KL = log(sigma_p/sigma_q) + (sigma_q^2 + (mu_q-mu_p)^2) / (2*sigma_p^2) - 0.5
    """
    post_std  = F.softplus(post_log_std)  + 1e-4
    prior_std = F.softplus(prior_log_std) + 1e-4

    kl = (
        torch.log(prior_std / post_std)
        + (post_std ** 2 + (post_mean - prior_mean) ** 2) / (2 * prior_std ** 2)
        - 0.5
    )
    # Free bits: clip KL below free_bits to avoid punishing useful uncertainty
    kl = torch.clamp(kl, min=free_bits)
    return kl.mean()


def reconstruction_loss(
    obs_pred: torch.Tensor,
    obs_true: torch.Tensor,
) -> torch.Tensor:
    """
    Binary cross-entropy between predicted and true images.
    Assumes obs in [0, 1].
    """
    return F.binary_cross_entropy(obs_pred, obs_true, reduction="mean")


def reward_loss(
    reward_pred: torch.Tensor,
    reward_true: torch.Tensor,
) -> torch.Tensor:
    return F.mse_loss(reward_pred, reward_true)


def continue_loss(
    cont_logits: torch.Tensor,
    done: torch.Tensor,
) -> torch.Tensor:
    """BCE loss on episode continuation (1 - done)."""
    targets = (1.0 - done.float())
    return F.binary_cross_entropy_with_logits(cont_logits, targets)


def world_model_loss(
    obs_pred, obs_true,
    reward_pred, reward_true,
    cont_logits, done,
    all_dists: List[Dict[str, torch.Tensor]],
    beta_kl: float = 1.0,
    free_bits: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """
    Aggregate world model loss across a sequence.

    Returns a dict with individual loss components for logging.
    """
    rec  = reconstruction_loss(obs_pred, obs_true)
    rew  = reward_loss(reward_pred, reward_true)
    cont = continue_loss(cont_logits, done)

    # Average KL over time steps
    kl = torch.stack([
        kl_divergence_loss(
            d["post_mean"], d["post_log_std"],
            d["prior_mean"], d["prior_log_std"],
            free_bits=free_bits,
        )
        for d in all_dists
    ]).mean()

    total = rec + rew + cont + beta_kl * kl
    return {
        "loss_total":         total,
        "loss_reconstruction": rec,
        "loss_reward":         rew,
        "loss_continue":       cont,
        "loss_kl":             kl,
    }
