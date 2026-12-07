from pathlib import Path
from itertools import combinations
import numpy as np

import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from src.utils.callback import MetricsCallback

from celeste_rl.bridge import CelesteBridge, DebugRcClient
from celeste_rl.lockstep import LockstepBridge
from celeste_rl.env import CelesteRoomEnv
from celeste_rl.reward import RewardConfig
from celeste_rl.schema import ACTION_INPUTS, MENU_INPUTS

class DiscreteCelesteActions(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)

        enabled = [i for i, name in enumerate(ACTION_INPUTS) if name not in MENU_INPUTS]

        max_inputs = 3 # max amount of simulatenous inputs (3 or 4)
        n = len(ACTION_INPUTS)
        self.actions = [np.zeros(n, dtype=np.int8)]

        invalid_pairs = {
            (0,1), (2,3), (16,17), (18,19), (20,21), (22,23), (4,5), (6,7), (8,9), (10,11)
        }
        disabled_keys = [12, 13, 14, 15]
        # disabled_keys.extend([0, 3, 16, 19])

        for k in range(1, max_inputs+1):
            for combo in combinations(enabled, k):
                if any((a in combo and b in combo) or
                       (a in disabled_keys or b in disabled_keys)
                       for a, b in invalid_pairs):
                    continue

                action = np.zeros(n, dtype=np.int8)
                action[list(combo)] = 1
                self.actions.append(action)

        self.action_space = gym.spaces.Discrete(len(self.actions))

    def action(self, action):
        return self.actions[int(action)].copy()

class ActionRepeat(gym.Wrapper):
    def __init__(self, env, repeat=1):
        super().__init__(env)
        self.repeat = repeat

    @property
    def actions(self):
        return self.env.actions
    
    def step(self, action):
        total_reward = 0.0

        for _ in range(self.repeat):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward

            if terminated or truncated:
                break

        return obs, total_reward, terminated, truncated, info

class BaseDQNAgent():
    def create_env(self, model_class=DQN, model_name="base_dqn"):
        http_bridge = CelesteBridge(
            tas_path=Path("data/tas/training.tas"),
            client=DebugRcClient(port=32270),
        )
        bridge = LockstepBridge(http_bridge)
        
        base_env = Monitor(
            CelesteRoomEnv(
                bridge=bridge,
                reward_config=RewardConfig(version="rew-v2"),
            ),
            info_keywords=("is_success",),
        )
        env = DiscreteCelesteActions(base_env)

        model = model_class(
            "MultiInputPolicy",
            env,
            learning_rate=3e-4,
            buffer_size=100_000,
            learning_starts=10_000,
            batch_size=256,
            gamma=1.0,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=10_000,
            exploration_fraction=0.2,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.05,
            policy_kwargs=dict(net_arch=[256, 256]),
            verbose=1,
            tensorboard_log=f"./logs/{model_name}/",
        )

        return model, env

    def train_dqn(self, model, env, total_timesteps, save_freq, model_name="base_dqn"):
        model.learn(total_timesteps=total_timesteps, callback=MetricsCallback(save_freq=save_freq, csv_path=f"logs/{model_name}_metrics.csv"))

        model.save(f"checkpoints/{model_name}")
        env.close()

    def run(self, total_timesteps, save_freq, n=None):
        model_name = f"base_dqn({n})" if n is not None else "base_dqn"
        model, env = self.create_env(DQN, model_name=model_name)
        self.train_dqn(model, env, total_timesteps, save_freq, model_name=model_name)