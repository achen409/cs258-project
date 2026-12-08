from pathlib import Path
from celeste_rl.bridge import CelesteBridge, DebugRcClient
from celeste_rl.lockstep import LockstepBridge
from celeste_rl.env import CelesteRoomEnv
from celeste_rl.reward import RewardConfig
from celeste_rl.schema import ACTION_INPUTS
from celeste_rl.actions import to_line
from celeste_rl.actions import disabled_mask, apply_disabled

from stable_baselines3 import PPO, DQN
from src.agents.base_dqn_agent import DiscreteCelesteActions

import numpy as np
import argparse

def evaluate_ppo(checkpoint_path:str=None):
    if checkpoint_path is None:
        return
    
    http_bridge = CelesteBridge(
        tas_path=Path("data/tas/training.tas"),
        client=DebugRcClient(port=32270),
    )
    bridge = LockstepBridge(http_bridge)
    env = CelesteRoomEnv(
        bridge=bridge,
        reward_config=RewardConfig(version="rew-v2"),
    )

    model = PPO.load(checkpoint_path, env=env)
    obs, info = env.reset()

    trajectory = []

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        trajectory.append(action)

        if terminated or truncated:
            print(f"Episode ending: {info.get("ending")}")
            print(f"Reward: {reward:.5f}")
            break

    env.close()

    return trajectory

def evaluate_dqn(checkpoint_path:str=None):
    if checkpoint_path is None:
        return
    
    http_bridge = CelesteBridge(
        tas_path=Path("data/tas/training.tas"),
        client=DebugRcClient(port=32270),
    )
    bridge = LockstepBridge(http_bridge)
    base_env = CelesteRoomEnv(
        bridge=bridge,
        reward_config=RewardConfig(version="rew-v2"),
    )
    env = DiscreteCelesteActions(base_env)

    model = DQN.load(checkpoint_path, env=env)

    obs, info = env.reset()

    trajectory = []

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        decoded_action = env.action(action)
        trajectory.append(decoded_action)

        if terminated or truncated:
            print(f"Episode ending: {info.get("ending")}")
            print(f"Reward: {reward:.5f}")
            break

    env.close()

    return trajectory

def get_tas_file(trajectory, path):
    mask = disabled_mask(("S", "Q", "N"))
    tas_lines = [
        to_line(apply_disabled(action, mask))
        for action in trajectory
    ]

    with open(path, "w") as f:
        f.write("\n".join(tas_lines) + "\n")

    print(f"TAS file generated at {path}")

if __name__ == "__main__":
    # argument parser
    parser = argparse.ArgumentParser(description="Run specified agents")
    # path examples
    # checkpoints/aux_ppo(3)
    # checkpoints/bc_dqn(2)
    parser.add_argument(
        "--path",
        type=str,
        default=None,
        help="Path of checkpoint file",
    )
    parser.add_argument(
        "--algo",
        type=str,
        required=True,
        choices=["ppo", "dqn"],
        help="Algorithm type to evaluate: 'ppo' or 'dqn'",
    )

    args = parser.parse_args()

    # evaluation time
    trajectory = None
    if args.algo == "ppo":
        trajectory = evaluate_ppo(args.path)
    elif args.algo == "dqn":
        trajectory = evaluate_dqn(args.path)

    # return tas file
    get_tas_file(trajectory, "data/tas/evaluation.tas")