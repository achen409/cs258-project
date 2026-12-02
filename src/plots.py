import pandas as pd
import matplotlib.pyplot as plt

# read data
base_ppo_df = pd.read_csv("logs/base_ppo_metrics.csv")
bc_ppo_df = pd.read_csv("logs/bc_ppo_metrics.csv")
aux_ppo_df = pd.read_csv("logs/aux_ppo_metrics.csv")

# plots
# reward
plt.clf()
plt.plot(base_ppo_df["timesteps"], base_ppo_df["mean_episode_reward"], label="Baseline PPO")
plt.plot(bc_ppo_df["timesteps"], bc_ppo_df["mean_episode_reward"], label="BC + PPO")
plt.plot(aux_ppo_df["timesteps"], aux_ppo_df["mean_episode_reward"], label="PPO w/auxiliary loss")
plt.xlabel("Timesteps")
plt.ylabel("Mean Episode Reward")
plt.title("PPO Training Performance")
plt.grid(alpha=0.3)
plt.legend()
plt.savefig("plots/rewards_plot.png")

# episode length
plt.clf()
plt.plot(base_ppo_df["timesteps"], base_ppo_df["mean_episode_length"], label="Baseline PPO")
plt.plot(bc_ppo_df["timesteps"], bc_ppo_df["mean_episode_length"], label="BC + PPO")
plt.plot(aux_ppo_df["timesteps"], aux_ppo_df["mean_episode_length"], label="PPO w/auxiliary loss")
plt.xlabel("Timesteps")
plt.ylabel("Mean Episode Length")
plt.title("PPO Episode Length")
plt.grid(alpha=0.3)
plt.legend()
plt.savefig("plots/episode_length_plot.png")

# BC loss
bc_pretrain_df1 = pd.read_csv("logs/bc_pretrain(1).csv")
bc_pretrain_df2 = pd.read_csv("logs/bc_pretrain(2).csv")

plt.clf()
plt.plot(bc_pretrain_df1["epoch"], bc_pretrain_df1["loss"], label="BC + PPO")
plt.plot(bc_pretrain_df2["epoch"], bc_pretrain_df2["loss"], label="BC + PPO (Aux Loss)")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Behavior Cloning Loss")
plt.grid(alpha=0.3)
plt.legend()
plt.savefig("plots/bc_loss_plot.png")