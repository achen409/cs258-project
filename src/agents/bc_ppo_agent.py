from stable_baselines3 import PPO
from src.utils.behavior_cloning import behavior_clone
from src.agents.base_ppo_agent import create_env, run_ppo
from pathlib import Path

# stage 0: Create env
model, env = create_env(PPO, model_name="bc_ppo")

# stage 1: Behavior cloning
dataset_path = Path("runs/route-fit/20261201-233110/dataset.npz")
behavior_clone(model, dataset_path, path="logs/bc_pretrain(1).csv", debug=True, record=True)
model.save("checkpoints/bc_pretrained(1)")

# stage 2: PPO fine-tuning
run_ppo(model, env, model_name="bc_ppo")