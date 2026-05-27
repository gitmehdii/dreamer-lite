"""
Training script for Dreamer-Lite world model.

Usage:
    python src/train.py --env CartPole-v1 --epochs 50 --batch-size 32
"""

import argparse
import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
import gymnasium as gym

from rssm import RSSM
from networks import Encoder, Decoder, RewardPredictor, ContinuePredictor
from losses import world_model_loss


# ─── Replay Buffer ────────────────────────────────────────────────────────────

class ReplayBuffer:
    """Simple episode-based replay buffer storing (obs, action, reward, done)."""

    def __init__(self, capacity: int = 10_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, episode: list):
        """Push a full episode (list of (obs, action, reward, done))."""
        self.buffer.append(episode)

    def sample(self, batch_size: int, seq_len: int):
        """Sample `batch_size` sub-sequences of length `seq_len`."""
        obs_batch, act_batch, rew_batch, done_batch = [], [], [], []
        for _ in range(batch_size):
            ep = random.choice(self.buffer)
            if len(ep) <= seq_len:
                start = 0
            else:
                start = random.randint(0, len(ep) - seq_len - 1)
            seq = ep[start : start + seq_len]
            obs_batch.append([s[0] for s in seq])
            act_batch.append([s[1] for s in seq])
            rew_batch.append([s[2] for s in seq])
            done_batch.append([s[3] for s in seq])
        return (
            torch.tensor(np.array(obs_batch), dtype=torch.float32),   # (B, T, C, H, W)
            torch.tensor(np.array(act_batch), dtype=torch.float32),   # (B, T, action_dim)
            torch.tensor(np.array(rew_batch), dtype=torch.float32),   # (B, T)
            torch.tensor(np.array(done_batch), dtype=torch.float32),  # (B, T)
        )


# ─── Data Collection ──────────────────────────────────────────────────────────

def collect_episode(env, action_dim: int):
    """Run one random episode and return a list of transitions."""
    obs, _ = env.reset()
    episode = []
    done = False
    while not done:
        action = env.action_space.sample()
        action_onehot = np.zeros(action_dim)
        action_onehot[action] = 1.0
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        # Resize obs to (3, 64, 64) if needed
        obs_tensor = preprocess_obs(obs)
        episode.append((obs_tensor, action_onehot, reward, float(done)))
        obs = next_obs
    return episode


def preprocess_obs(obs: np.ndarray) -> np.ndarray:
    """Normalize and reshape observation to (3, 64, 64)."""
    import cv2
    if obs.ndim == 1:
        # For vector envs (CartPole), create a dummy 64x64 image
        img = np.zeros((64, 64, 3), dtype=np.float32)
        bar_h = int(np.clip(obs[0] * 10 + 32, 0, 63))
        img[bar_h, :, :] = 1.0
    else:
        img = cv2.resize(obs, (64, 64)).astype(np.float32) / 255.0
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
    return img.transpose(2, 0, 1)  # (3, 64, 64)


# ─── Training Loop ────────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    env = gym.make(args.env)
    action_dim = env.action_space.n

    # Models
    encoder    = Encoder(in_channels=3, embed_dim=128).to(device)
    rssm       = RSSM(latent_dim=32, hidden_dim=256, action_dim=action_dim, embed_dim=128).to(device)
    decoder    = Decoder(latent_dim=32, hidden_dim=256, out_channels=3).to(device)
    rew_pred   = RewardPredictor(latent_dim=32, hidden_dim=256).to(device)
    cont_pred  = ContinuePredictor(latent_dim=32, hidden_dim=256).to(device)

    params = (
        list(encoder.parameters()) + list(rssm.parameters()) +
        list(decoder.parameters()) + list(rew_pred.parameters()) +
        list(cont_pred.parameters())
    )
    optimizer = optim.Adam(params, lr=args.lr, eps=1e-5)

    buffer = ReplayBuffer(capacity=args.buffer_size)

    # Pre-fill buffer
    print(f"Collecting {args.prefill} random episodes...")
    for _ in range(args.prefill):
        buffer.push(collect_episode(env, action_dim))

    log_dir = Path("experiments")
    log_dir.mkdir(exist_ok=True)

    losses_history = []

    for epoch in range(1, args.epochs + 1):
        # Collect new episode
        buffer.push(collect_episode(env, action_dim))

        # Sample batch: (B, T, ...)
        obs, actions, rewards, dones = buffer.sample(args.batch_size, args.seq_len)
        obs     = obs.to(device)        # (B, T, 3, 64, 64)
        actions = actions.to(device)    # (B, T, action_dim)
        rewards = rewards.to(device)    # (B, T)
        dones   = dones.to(device)      # (B, T)

        B, T, C, H, W = obs.shape

        # Encode all observations: (B*T, embed_dim) → (T, B, embed_dim)
        obs_flat = obs.view(B * T, C, H, W)
        embeds   = encoder(obs_flat).view(B, T, -1).permute(1, 0, 2)
        actions_t = actions.permute(1, 0, 2)  # (T, B, action_dim)

        # RSSM rollout
        h_seq, z_seq, all_dists = rssm.rollout_observe(embeds, actions_t)
        # h_seq, z_seq: (T, B, dim)

        # Decode
        h_flat   = h_seq.reshape(T * B, -1)
        z_flat   = z_seq.reshape(T * B, -1)
        obs_pred = decoder(h_flat, z_flat).view(B, T, C, H, W)
        rew_pred_val  = rew_pred(h_flat, z_flat).view(B, T)
        cont_logits   = cont_pred(h_flat, z_flat).view(B, T)

        # Loss
        losses = world_model_loss(
            obs_pred.permute(1, 0, 2, 3, 4).reshape(T * B, C, H, W),
            obs.permute(1, 0, 2, 3, 4).reshape(T * B, C, H, W),
            rew_pred_val.permute(1, 0).reshape(T * B),
            rewards.permute(1, 0).reshape(T * B),
            cont_logits.permute(1, 0).reshape(T * B),
            dones.permute(1, 0).reshape(T * B),
            all_dists,
            beta_kl=args.beta_kl,
            free_bits=args.free_bits,
        )

        optimizer.zero_grad()
        losses["loss_total"].backward()
        torch.nn.utils.clip_grad_norm_(params, 100.0)
        optimizer.step()

        losses_history.append({k: v.item() for k, v in losses.items()})

        if epoch % 10 == 0:
            print(
                f"Epoch {epoch:4d}/{args.epochs} | "
                f"total={losses['loss_total'].item():.4f} | "
                f"recon={losses['loss_reconstruction'].item():.4f} | "
                f"kl={losses['loss_kl'].item():.4f}"
            )

    # Save checkpoint
    checkpoint = {
        "encoder": encoder.state_dict(),
        "rssm":    rssm.state_dict(),
        "decoder": decoder.state_dict(),
    }
    ckpt_path = log_dir / "world_model.pt"
    torch.save(checkpoint, ckpt_path)
    print(f"\nCheckpoint saved → {ckpt_path}")
    env.close()
    return losses_history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env",         default="CartPole-v1")
    parser.add_argument("--epochs",      type=int,   default=100)
    parser.add_argument("--batch-size",  type=int,   default=16)
    parser.add_argument("--seq-len",     type=int,   default=16)
    parser.add_argument("--prefill",     type=int,   default=50)
    parser.add_argument("--buffer-size", type=int,   default=5000)
    parser.add_argument("--lr",          type=float, default=6e-4)
    parser.add_argument("--beta-kl",     type=float, default=1.0)
    parser.add_argument("--free-bits",   type=float, default=1.0)
    args = parser.parse_args()
    train(args)
