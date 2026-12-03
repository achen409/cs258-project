from stable_baselines3 import PPO
from src.utils.behavior_cloning import behavior_clone_ppo
from src.agents.base_ppo_agent import BasePPOAgent
from pathlib import Path

class BCPPOAgent(BasePPOAgent):
    def run(self, total_timesteps, save_freq, n=None):
        # stage 0: create env
        model_name = f"bc_ppo({n})" if n is not None else "bc_ppo"
        model, env = self.create_env(PPO, model_name=model_name)

        # stage 1: behavior cloning
        dataset_path = Path("runs/route-fit/20261201-233110/dataset.npz")
        behavior_clone_ppo(model, dataset_path, path=f"logs/bc_pretrain(1-{n}).csv", debug=True, record=True)
        model.save(f"checkpoints/bc_pretrained(1-{n})")

        # stage 2: PPO fine-tuning
        self.train_ppo(model, env, total_timesteps, save_freq, model_name=model_name)