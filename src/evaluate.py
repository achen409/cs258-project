from pathlib import Path
from celeste_rl.bridge import CelesteBridge, DebugRcClient
from celeste_rl.lockstep import LockstepBridge
from celeste_rl.env import CelesteRoomEnv
from celeste_rl.reward import RewardConfig

from stable_baselines3 import PPO, DQN
from src.agents.base_dqn_agent import DiscreteCelesteActions

import time
import argparse

def evaluate_ppo(checkpoint_path:str=None):
    if checkpoint_path is None:
        return
    
    http_bridge = CelesteBridge(
        tas_path=Path("data/tas/evaluation.tas"),
        client=DebugRcClient(port=32270),
    )
    bridge = LockstepBridge(http_bridge)
    env = CelesteRoomEnv(
        bridge=bridge,
        reward_config=RewardConfig(version="rew-v2"),
    )

    model = PPO.load(checkpoint_path, env=env)

    obs, info = env.reset()

    frame_duration = 1 / 15
    next_frame = time.perf_counter()

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        next_frame += frame_duration
        remaining = next_frame - time.perf_counter()

        if remaining > 0:
            time.sleep(remaining)
        else:
            next_frame = time.perf_counter()

        if terminated or truncated:
            print(f"Episode ending: {info.get("ending")}")
            print(f"Reward: {reward:.5f}")
            break

    env.close()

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

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            print(f"Episode ending: {info.get("ending")}")
            print(f"Reward: {reward:.5f}")
            break

    env.close()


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
    if args.algo == "ppo":
        evaluate_ppo(args.path)
    elif args.algo == "dqn":
        evaluate_dqn(args.path)