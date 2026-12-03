from pathlib import Path
from celeste_rl.bridge import CelesteBridge, DebugRcClient
from celeste_rl.lockstep import LockstepBridge
from celeste_rl.env import CelesteRoomEnv
from celeste_rl.reward import RewardConfig

from stable_baselines3 import PPO, DQN
from src.agents.base_dqn_agent import DiscreteCelesteActions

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

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            print(f"Episode ending: {info.get("ending")}")
            print(f"Reward: {reward:.5f}")
            break

    env.close()

def evaluate_dqn(checkpoint_path:str=None):
    if checkpoint_path is None:
        return
    
    http_bridge = CelesteBridge(
        tas_path=Path("data/tas/evaluation.tas"),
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
    # TODO: argument parser
    # evaluate_ppo("checkpoints/aux_ppo(3)")
    evaluate_dqn("checkpoints/bc_dqn(2)")