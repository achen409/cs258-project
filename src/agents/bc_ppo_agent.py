from stable_baselines3 import PPO
from src.utils.ppo_callback import MetricsCallback
from src.utils.behavior_cloning import behavior_clone
from pathlib import Path

from celeste_rl.bridge import CelesteBridge, DebugRcClient
from celeste_rl.lockstep import LockstepBridge
from celeste_rl.env import CelesteRoomEnv
from celeste_rl.reward import RewardConfig
from celeste_rl.training.policy import CelestePolicy, policy_kwargs

dataset_path = Path("runs/route-fit/20261201-233110/dataset.npz")

http_bridge = CelesteBridge(
    tas_path=Path("data/tas/training.tas"),
    client=DebugRcClient(port=32270),
)
bridge = LockstepBridge(http_bridge)

env = CelesteRoomEnv(
    bridge=bridge,
    reward_config=RewardConfig(version="rew-v2"),
)

Path("checkpoints").mkdir(parents=True, exist_ok=True)

model = PPO(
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
    tensorboard_log="./logs/bc_ppo/",
)

# stage 1: Behavior cloning
behavior_clone(model, dataset_path, path="logs/bc_pretrain(1).csv", record=True)
model.save("checkpoints/bc_pretrained(1)")

# stage 2: PPO fine-tuning
model.learn(
    total_timesteps=100_000,
    callback=MetricsCallback(save_freq=10_000, csv_path="logs/bc_ppo_metrics.csv"),
)

model.save("checkpoints/bc_ppo")
env.close()