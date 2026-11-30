# src/agents/ppo_agent_run.py

from stable_baselines3 import PPO
from src.utils.ppo_callback import MetricsCallback
from pathlib import Path

from celeste_rl.bridge import CelesteBridge, DebugRcClient
from celeste_rl.lockstep import LockstepBridge
from celeste_rl.env import CelesteRoomEnv
from celeste_rl.reward import RewardConfig
from celeste_rl.training.policy import CelestePolicy, policy_kwargs

http_bridge = CelesteBridge(
    tas_path=Path("data/tas/training.tas"),
    client=DebugRcClient(port=32270),
)
bridge = LockstepBridge(http_bridge)
# bridge = CelesteBridge(
#     tas_path=Path("C:/Users/chenk/OneDrive/Desktop/Programs/cs258/cs258-project/data/tas/training.tas"),
# )

env = CelesteRoomEnv(
    bridge=bridge,
    reward_config=RewardConfig(version="rew-v2"),
)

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
    tensorboard_log="./logs/simple_ppo/",
)
model.learn(total_timesteps=100_000, callback=MetricsCallback(save_freq=10_000))

model.save("checkpoints/simple_ppo")
env.close()