import csv
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

class MetricsCallback(BaseCallback):
    def __init__(self, save_freq=10_000, csv_path="logs/base_ppo_metrics.csv"):
        super().__init__()
        self.save_freq = save_freq
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

        self.csv_file = None
        self.writer = None

    def _on_training_start(self):
        self.csv_file = open(self.csv_path, "w", newline="")
        self.writer = csv.DictWriter(
            self.csv_file,
            fieldnames=[
                "timesteps",
                "mean_episode_reward",
                "mean_episode_length",
            ],
        )
        self.writer.writeheader()

    def _on_step(self):
        if self.n_calls % self.save_freq != 0:
            return True

        rewards = self.model.ep_info_buffer

        if rewards:
            self.writer.writerow({
                "timesteps": self.num_timesteps,
                "mean_episode_reward": sum(
                    ep["r"] for ep in rewards
                ) / len(rewards),
                "mean_episode_length": sum(
                    ep["l"] for ep in rewards
                ) / len(rewards),
            })
            self.csv_file.flush()

        return True

    def _on_training_end(self):
        if self.csv_file:
            self.csv_file.close()
