from stable_baselines3 import DQN
from src.utils.behavior_cloning import behavior_clone_dqn
from src.agents.base_dqn_agent import BaseDQNAgent
from pathlib import Path

class BCDQNAgent(BaseDQNAgent):
    def run(self, total_timesteps, save_freq, n=None):
        # stage 0: create env
        model_name = f"bc_dqn({n})" if n is not None else "bc_dqn"
        model, env = self.create_env(DQN, model_name=model_name)

        # stage 1: behavior clone
        dataset_path = Path("runs/route-fit/20261201-233110/dataset.npz")
        behavior_clone_dqn(model, dataset_path, env.actions, path=f"logs/bc_pretrain(3-{n}).csv", debug=True, record=True)
        model.save(f"checkpoints/bc_pretrained(3-{n})")

        # stage 2: finetuning with DQN
        self.train_dqn(model, env, total_timesteps, save_freq, model_name=model_name)