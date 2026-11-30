import pandas as pd
import matplotlib.pyplot as plt

# read data
df = pd.read_csv("logs/base_ppo_metrics.csv")

# plotting
plt.plot(df["timesteps"], df["mean_episode_reward"])
plt.xlabel("Timesteps")
plt.ylabel("Mean Episode Reward")
plt.title("PPO Training Performance")
plt.savefig("plots/reward.png")
plt.show()