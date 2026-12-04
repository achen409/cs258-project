from stable_baselines3 import DQN
from src.utils.behavior_cloning import behavior_clone_dqn
from src.agents.base_dqn_agent import BaseDQNAgent
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

OBS_KEYS = ("player", "actions", "history_valid", "grid", "context")

# aux loss dqn
class AuxDQN(DQN):
    def load_demonstrations(self, path, action_vectors, batch_size=64, updates=4, bc_coef=0.05):
        with np.load(path) as data:
            self.demo_obs = {
                key: torch.as_tensor(data[f"obs_{key}"], device=self.device)
                for key in OBS_KEYS
            }
            expert_actions = data["actions"]

        # map expert multibinary actions to discrete DQN actions
        action_lookup = {
            tuple(np.flatnonzero(a)): i
            for i, a in enumerate(action_vectors)
        }
    
        labels = []
        for frame, action in enumerate(expert_actions):
            key = tuple(np.flatnonzero(action))
            if key not in action_lookup:
                raise ValueError(
                    f"Demo frame {frame}: action {key} is not in the DQN action space. "
                    "Increase max_inputs or adjust the demonstrations."
                )
            labels.append(action_lookup[key])

        self.demo_actions = torch.as_tensor(labels, dtype=torch.long, device=self.device)

        self.demo_batch_size = batch_size
        self.demo_updates = updates
        self.bc_coef = bc_coef

    def train(self, gradient_steps: int, batch_size: int = 100):
        # normal training
        super().train(gradient_steps=gradient_steps, batch_size=batch_size)

        # aux bc updates
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []

        for _ in range(self.demo_updates):
            idx = torch.randint(len(self.demo_actions), (self.demo_batch_size,), device=self.device)

            obs = {key: value[idx] for key, value in self.demo_obs.items()}
            targets = self.demo_actions[idx]

            q_values = self.policy.q_net(obs)
            bc_loss = F.cross_entropy(q_values, targets)

            self.policy.optimizer.zero_grad()
            (self.bc_coef * bc_loss).backward()
            self.policy.optimizer.step()

            losses.append(bc_loss.item())

        if losses:
            self.logger.record("train/aux_bc_loss", np.mean(losses))

# agent
class AuxDQNAgent(BaseDQNAgent):
    def run(self, total_timesteps, save_freq, n=None):
        # stage 0: model and env init
        model_name = f"aux_dqn({n})" if n is not None else "aux_dqn"
        model, env = self.create_env(AuxDQN, model_name=model_name)

        # stage 1: load demos + BC pretrain
        dataset_path = Path("runs/route-fit/20261201-233110/dataset.npz")
        model.load_demonstrations(dataset_path, action_vectors=env.actions, bc_coef=0.05, updates=4)

        behavior_clone_dqn(model, dataset_path, env.actions, path=f"logs/bc_pretrain(4-{n}).csv", debug=True, record=True)
        model.save(f"checkpoints/bc_pretrained(4-{n})")

        # stage 2: DQN finetune w/ auxiliary BC updates
        self.train_dqn(model, env, total_timesteps, save_freq, model_name=model_name)