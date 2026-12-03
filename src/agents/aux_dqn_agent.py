from stable_baselines3 import DQN
from src.utils.behavior_cloning import behavior_clone_dqn
from src.agents.base_dqn_agent import BaseDQNAgent
from pathlib import Path

class AuxDQNAgent(BaseDQNAgent):
    def run(self, total_timesteps, save_freq, n=None):
        pass