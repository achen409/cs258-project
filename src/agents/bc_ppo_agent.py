import numpy as np
import torch as th
import torch.nn.functional as F

from stable_baselines3 import PPO
from src.utils.ppo_callback import MetricsCallback
from pathlib import Path

from celeste_rl.bridge import CelesteBridge, DebugRcClient
from celeste_rl.lockstep import LockstepBridge
from celeste_rl.env import CelesteRoomEnv
from celeste_rl.reward import RewardConfig
from celeste_rl.training.policy import CelestePolicy, policy_kwargs

OBS_KEYS = ("player", "actions", "history_valid", "grid", "context")


def behavior_clone(model, dataset_path, epochs=400, batch_size=64, lr=1e-3):
    with np.load(dataset_path) as data:
        observations = {
            key: th.as_tensor(data[f"obs_{key}"], device=model.device)
            for key in OBS_KEYS
        }
        targets = th.as_tensor(
            data["actions"], dtype=th.float32, device=model.device
        )

    policy = model.policy
    policy.set_training_mode(True)
    optimizer = th.optim.Adam(policy.parameters(), lr=lr)

    count = targets.shape[0]

    for epoch in range(epochs):
        order = th.randperm(count, device=model.device)
        losses = []

        for start in range(0, count, batch_size):
            idx = order[start:start + batch_size]
            batch = {key: value[idx] for key, value in observations.items()}

            logits = policy.get_distribution(batch).distribution.logits
            loss = F.binary_cross_entropy_with_logits(logits, targets[idx])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        if epoch % 20 == 0:
            print(f"BC epoch {epoch}: loss={np.mean(losses):.5f}")

    policy.set_training_mode(False)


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

# Stage 1: Behavior cloning
behavior_clone(model, dataset_path)
model.save("checkpoints/bc_pretrained")

# Stage 2: PPO fine-tuning
model.learn(
    total_timesteps=100_000,
    callback=MetricsCallback(save_freq=10_000, csv_path="logs/bc_ppo_metrics.csv"),
)

model.save("checkpoints/bc_ppo")
env.close()