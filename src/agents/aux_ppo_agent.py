# bc + ppo with auxiliary loss

import numpy as np
import torch
import torch.nn.functional as F

from stable_baselines3 import PPO
from src.utils.ppo_callback import MetricsCallback
from src.utils.behavior_cloning import behavior_clone
from pathlib import Path

from celeste_rl.bridge import CelesteBridge, DebugRcClient
from celeste_rl.lockstep import LockstepBridge
from celeste_rl.env import CelesteRoomEnv
from celeste_rl.reward import RewardConfig
from celeste_rl.training.policy import CelestePolicy, policy_kwargs

OBS_KEYS = ("player", "actions", "history_valid", "grid", "context")

# auxiliary loss PPO class
class AuxPPO(PPO):
    def load_demonstrations(self, path, batch_size=64, updates=4, bc_coef=0.05):
        with np.load(path) as data:
            self.demo_obs = {
                key: torch.as_tensor(data[f"obs_{key}"], device=self.device)
                for key in OBS_KEYS
            }
            self.demo_actions = torch.as_tensor(
                data["actions"], dtype=torch.float32, device=self.device
            )

        self.demo_batch_size = batch_size
        self.demo_updates = updates
        self.bc_coef = bc_coef

    def train(self):
        # normal ppo training
        super().train()

        # auxiliary behavior-cloning updates
        self.policy.set_training_mode(True)
        losses = []

        for _ in range(self.demo_updates):
            idx = torch.randint(len(self.demo_actions), (self.demo_batch_size,), device=self.device)

            obs = {key: value[idx] for key, value in self.demo_obs.items()}
            targets = self.demo_actions[idx]

            logits = self.policy.get_distribution(obs).distribution.logits
            bc_loss = F.binary_cross_entropy_with_logits(logits, targets)

            self.policy.optimizer.zero_grad()
            (self.bc_coef * bc_loss).backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

            losses.append(bc_loss.item())

        self.policy.set_training_mode(False)
        self.logger.record("train/aux_bc_loss", np.mean(losses))


# ============================ running the agent ========================================
# model init
http_bridge = CelesteBridge(
    tas_path=Path("data/tas/training.tas"),
    client=DebugRcClient(port=32270),
)
bridge = LockstepBridge(http_bridge)
env = CelesteRoomEnv(
    bridge=bridge,
    reward_config=RewardConfig(version="rew-v2"),
)

model = AuxPPO(
    CelestePolicy,
    env,
    policy_kwargs=policy_kwargs(),
    n_steps=1024,
    batch_size=256,
    n_epochs=4,
    learning_rate=3e-4,
    gamma=1.0,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    verbose=1,
    tensorboard_log="./logs/aux_ppo/",
)

# load demos
dataset_path = Path("runs/route-fit/20261201-233110/dataset.npz")
model.load_demonstrations(dataset_path, bc_coef=0.05, updates=4)

# BC pretrain
behavior_clone(model, dataset_path, path="logs/bc_pretrain(2).csv", record=True)
model.save("checkpoints/bc_pretrained(2)")

# PPO finetune w/ auxiliary BC updates
model.learn(
    total_timesteps=100_000,
    callback=MetricsCallback(save_freq=10_000, csv_path="logs/aux_ppo_metrics.csv"),
)

model.save("checkpoints/aux_ppo")
env.close()