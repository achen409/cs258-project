import pandas as pd
import matplotlib.pyplot as plt

# read data
df = pd.read_csv("logs/base_ppo_metrics.csv")

# plots
# reward
plt.plot(df["timesteps"], df["mean_episode_reward"])
plt.xlabel("Timesteps")
plt.ylabel("Mean Episode Reward")
plt.title("PPO Training Performance")
plt.savefig("plots/rewards_plot.png")
plt.show()

# episode length
plt.plot(df["timesteps"], df["mean_episode_length"])
plt.xlabel("Timesteps")
plt.ylabel("Mean Episode Length")
plt.title("PPO Episode Length")
plt.savefig("plots/episode_length_plot.png")
plt.show()