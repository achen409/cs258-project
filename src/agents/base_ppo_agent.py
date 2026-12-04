from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from src.utils.callback import MetricsCallback
from pathlib import Path

from celeste_rl.bridge import CelesteBridge, DebugRcClient
from celeste_rl.lockstep import LockstepBridge
from celeste_rl.env import CelesteRoomEnv
from celeste_rl.reward import RewardConfig
from celeste_rl.training.policy import CelestePolicy, policy_kwargs

class BasePPOAgent():
    # create env and model
    def create_env(self, model_class=PPO, model_name="base_ppo"):
        # environment
        http_bridge = CelesteBridge(
            tas_path=Path("data/tas/training.tas"),
            client=DebugRcClient(port=32270),
        )
        bridge = LockstepBridge(http_bridge)
        env = Monitor(
            CelesteRoomEnv(
                bridge=bridge,
                reward_config=RewardConfig(version="rew-v2"),
            ),
            info_keywords=("is_success",),
        )

        # agent creation and training
        model = model_class(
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
            tensorboard_log=f"./logs/{model_name}/",
        )

        return model, env

    # train ppo agent
    def train_ppo(self, model, env, total_timesteps, save_freq, model_name="base_ppo"):
        model.learn(total_timesteps=total_timesteps, callback=MetricsCallback(save_freq=save_freq, csv_path=f"logs/{model_name}_metrics.csv"))

        model.save(f"checkpoints/{model_name}")
        env.close()

    # baseline ppo run
    def run(self, total_timesteps, save_freq, n=None):
        model_name = f"base_ppo({n})" if n is not None else "base_ppo"
        model, env = self.create_env(PPO, model_name=model_name)
        self.train_ppo(model, env, total_timesteps, save_freq, model_name=model_name)