import csv
import time
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

class MetricsCallback(BaseCallback):
    def __init__(self, save_freq=10_000, csv_path="logs/metrics.csv"):
        super().__init__()
        self.save_freq = save_freq
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

        self.csv_file = None
        self.writer = None

    def _on_training_start(self):
        self.start_time = time.perf_counter()

        self.csv_file = open(self.csv_path, "w", newline="")
        self.writer = csv.DictWriter(
            self.csv_file,
            fieldnames=[
                "timesteps",
                "mean_episode_reward",
                "mean_episode_length",
                "success_rate",
                "time_elapsed",
            ],
        )
        self.writer.writeheader()

    def _on_step(self):
        if self.num_timesteps % self.save_freq != 0:
            return True

        episodes = list(self.model.ep_info_buffer)

        if episodes:
            self.writer.writerow({
                "timesteps": self.num_timesteps,
                "mean_episode_reward": sum(ep["r"] for ep in episodes) / len(episodes),
                "mean_episode_length": sum(ep["l"] for ep in episodes) / len(episodes),
                "success_rate": sum(ep["is_success"] for ep in episodes) / len(episodes),
                "time_elapsed": round(time.perf_counter() - self.start_time, 2),
            })

        return True

    def _on_training_end(self):
        if self.csv_file:
            self.csv_file.close()
