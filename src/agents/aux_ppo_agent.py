# bc + ppo with auxiliary loss

import numpy as np
import torch
import torch.nn.functional as F

from stable_baselines3 import PPO
from src.utils.behavior_cloning import behavior_clone_ppo
from src.agents.base_ppo_agent import BasePPOAgent
from pathlib import Path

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

# ============================ the agent ========================================
class AuxPPOAgent(BasePPOAgent):
    def run(self, total_timesteps, save_freq, n=None):
        # stage 0: model and env init
        model_name = f"aux_ppo({n})" if n is not None else "aux_ppo"
        model, env = self.create_env(AuxPPO, model_name=model_name)

        # stage 1: load demos + BC pretrain
        dataset_path = Path("runs/route-fit/20261201-233110/dataset.npz")
        model.load_demonstrations(dataset_path, bc_coef=0.05, updates=4)

        behavior_clone_ppo(model, dataset_path, path=f"logs/bc_pretrain(2-{n}).csv", debug=True, record=True)
        model.save(f"checkpoints/bc_pretrained(2-{n})")

        # stage 2: PPO finetune w/ auxiliary BC updates
        self.train_ppo(model, env, total_timesteps, save_freq, model_name=model_name)