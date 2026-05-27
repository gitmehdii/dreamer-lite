# 🌙 Dreamer-Lite

> A clean, from-scratch PyTorch reimplementation of the **DreamerV2 world model** — trained to *imagine* the future without interacting with the environment.

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=flat-square)

</div>

---

## 🧠 What is a World Model?

A **world model** is a neural network that learns an internal representation of an environment — then uses that representation to *simulate* future states without ever touching the real environment.

The key insight from [Hafner et al. (2019)](https://arxiv.org/abs/1912.01603):

> *"An agent that can dream about the consequences of its actions can learn much faster than one that only learns from real experience."*

Instead of trial-and-error in the real world, the agent learns a compact latent model of the world and trains its behavior entirely **inside its own imagination**.

---

## 🏗️ Architecture

```
Observation (image)
      │
      ▼
  ┌────────┐
  │Encoder │  CNN  →  embed (128-d)
  └────────┘
      │
      ▼
  ┌──────────────────────────────────────────┐
  │              RSSM                        │
  │                                          │
  │  h_t = GRU(h_{t-1}, z_{t-1}, a_{t-1})  │  ← deterministic path
  │  z_t ~ q(z | h_t, embed_t)              │  ← stochastic posterior
  │  z_t ~ p(z | h_t)                       │  ← stochastic prior (imagination)
  └──────────────────────────────────────────┘
      │
      ├──→  ┌─────────┐  → reconstructed image
      │     │ Decoder │
      │     └─────────┘
      │
      ├──→  ┌──────────────────┐  → predicted reward
      │     │ RewardPredictor  │
      │     └──────────────────┘
      │
      └──→  ┌────────────────────┐  → episode continues? (1-done)
            │ ContinuePredictor  │
            └────────────────────┘
```

### Key components

| Module | File | Description |
|---|---|---|
| `RSSM` | `src/rssm.py` | Recurrent State Space Model — the heart of Dreamer |
| `Encoder` | `src/networks.py` | Strided CNN: image → 128-d embedding |
| `Decoder` | `src/networks.py` | Transposed CNN: latent → reconstructed image |
| `RewardPredictor` | `src/networks.py` | MLP predicting scalar reward from latent state |
| `ContinuePredictor` | `src/networks.py` | Binary MLP: is the episode still running? |
| `world_model_loss` | `src/losses.py` | Reconstruction + KL + reward + continue losses |

---

## 📐 Training Objective

The world model is trained jointly on three losses:

```
L = L_reconstruction + L_reward + L_continue + β · KL(posterior ∥ prior)
```

**1. Reconstruction loss** — the decoder must recover the original image from the latent state:
```
L_rec = BCE(decoder(h, z), obs)
```

**2. KL divergence** — the posterior (with observation) must stay close to the prior (imagination only). **Free bits** technique prevents posterior collapse:
```
L_KL = max(KL(q(z|h,e) ∥ p(z|h)), free_bits)
```

**3. Reward & continue** — the model must also predict what happens next:
```
L_rew  = MSE(reward_pred, r_t)
L_cont = BCE(continue_pred, 1 - done_t)
```

---

## 🚀 Quick Start

```bash
# Clone & install
git clone https://github.com/gitmehdii/dreamer-lite
cd dreamer-lite
pip install -r requirements.txt

# Train the world model on CartPole (fast demo)
python src/train.py --env CartPole-v1 --epochs 100 --batch-size 16

# Train on a visual env
python src/train.py --env LunarLander-v2 --epochs 300 --batch-size 32
```

**Expected output:**
```
Training on cuda
Collecting 50 random episodes...
Epoch   10/100 | total=2.3481 | recon=1.8920 | kl=0.4561
Epoch   20/100 | total=1.9234 | recon=1.4891 | kl=0.4343
Epoch   50/100 | total=1.5102 | recon=1.0923 | kl=0.4179
...
Checkpoint saved → experiments/world_model.pt
```

---

## 📂 Project Structure

```
dreamer-lite/
├── src/
│   ├── rssm.py        # Recurrent State Space Model
│   ├── networks.py    # Encoder, Decoder, predictors
│   ├── losses.py      # World model loss (KL, recon, reward, continue)
│   └── train.py       # Training loop + replay buffer
├── experiments/       # Saved checkpoints
├── requirements.txt
└── README.md
```

---

## 📚 References

- Hafner et al. **"Dream to Control: Learning Behaviors by Latent Imagination"** (2019) — [arxiv:1912.01603](https://arxiv.org/abs/1912.01603)
- Hafner et al. **"Mastering Atari with Discrete World Models"** (DreamerV2, 2020) — [arxiv:2010.02193](https://arxiv.org/abs/2010.02193)
- Hafner et al. **"Mastering Diverse Domains through World Models"** (DreamerV3, 2023) — [arxiv:2301.04104](https://arxiv.org/abs/2301.04104)
- Ha & Schmidhuber **"World Models"** (2018) — [arxiv:1803.10122](https://arxiv.org/abs/1803.10122) — the original inspiration

---

## 👤 Author

**Mehdi AZOUZ** — [@gitmehdii](https://github.com/gitmehdii) — 4th year student @ EPITA
