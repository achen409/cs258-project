import pandas as pd
import matplotlib.pyplot as plt

# read data
base_ppo_df = pd.read_csv("logs/base_ppo_metrics.csv")
bc_ppo_df = pd.read_csv("logs/bc_ppo_metrics.csv")

# plots
# reward
plt.plot(base_ppo_df["timesteps"], base_ppo_df["mean_episode_reward"], label="Baseline PPO")
plt.plot(bc_ppo_df["timesteps"], bc_ppo_df["mean_episode_reward"], label="BC + PPO")
plt.xlabel("Timesteps")
plt.ylabel("Mean Episode Reward")
plt.title("PPO Training Performance")
plt.savefig("plots/rewards_plot.png")
plt.grid(alpha=0.3)
plt.legend()

# episode length
plt.plot(base_ppo_df["timesteps"], base_ppo_df["mean_episode_length"], label="Baseline PPO")
plt.plot(bc_ppo_df["timesteps"], bc_ppo_df["mean_episode_length"], label="BC + PPO")
plt.xlabel("Timesteps")
plt.ylabel("Mean Episode Length")
plt.title("PPO Episode Length")
plt.savefig("plots/episode_length_plot.png")
plt.grid(alpha=0.3)
plt.legend()

# BC loss
bc_pretrain_df = pd.read_csv("logs/bc_pretrain(1).csv")

plt.plot(bc_pretrain_df["epoch"], bc_pretrain_df["loss"])
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Behavior Cloning Loss")
plt.savefig("plots/bc_loss_plot.png")
plt.grid(alpha=0.3)