import glob
import pandas as pd
import matplotlib.pyplot as plt

# read data
def load_runs(pattern: str, x_col: str, y_col: str) -> pd.DataFrame:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No CSV files matched pattern: {pattern}")

    combined = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)

    stats = (
        combined.groupby(x_col)[y_col]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    stats["std"] = stats["std"].fillna(0)
    stats["sem"] = stats["std"] / (stats["count"] ** 0.5)
    return stats

# plot based on metric
def plot_metric(
    series: dict[str, tuple[str, str]],
    x_col: str,
    y_col: str,
    xlabel: str,
    ylabel: str,
    title: str,
    output_path: str,
    err_col: str = "sem",  # use "sem" for standard error
):
    plt.clf()
    for label, pattern in series.items():
        stats = load_runs(pattern, x_col=x_col, y_col=y_col)
        x = stats[x_col]
        mean = stats["mean"]
        err = stats[err_col]

        line, = plt.plot(x, mean, label=label)
        plt.fill_between(
            x,
            mean - err,
            mean + err,
            color=line.get_color(),
            alpha=0.2,
        )

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)


agents = {
    "Baseline PPO": "logs/base_ppo(*)_metrics.csv",
    "BC + PPO": "logs/bc_ppo(*)_metrics.csv",
    "PPO w/ auxiliary loss": "logs/aux_ppo(*)_metrics.csv",
    "Baseline DQN": "logs/base_dqn(*)_metrics.csv",
    "BC + DQN": "logs/bc_dqn(*)_metrics.csv",
    "DQN w/ auxiliary loss": "logs/aux_dqn(*)_metrics.csv"
}

# plots
# reward over timesteps
plot_metric(
    series=agents,
    x_col="timesteps",
    y_col="mean_episode_reward",
    xlabel="Timesteps",
    ylabel="Mean Episode Reward",
    title="Training Performance across Timesteps",
    output_path="plots/step_rewards_plot.png"
)
# episode length over timesteps
plot_metric(
    series=agents,
    x_col="timesteps",
    y_col="mean_episode_length",
    xlabel="Timesteps",
    ylabel="Mean Episode Length",
    title="Episode Length across Timesteps",
    output_path="plots/step_episode_length_plot.png",
)
# success rate over timesteps
plot_metric(
    series=agents,
    x_col="timesteps",
    y_col="success_rate",
    xlabel="Timesteps",
    ylabel="Success Rate",
    title="Success Rate across Timesteps",
    output_path="plots/step_success_rate_plot.png"
)
# time(s) over timesteps
plot_metric(
    series=agents,
    x_col="timesteps",
    y_col="time_elapsed",
    xlabel="Timesteps",
    ylabel="Time Elapsed (s)",
    title="Time (s) across Timesteps",
    output_path="plots/step_time_plot.png"
)
# reward over time
plot_metric(
    series=agents,
    x_col="time_elapsed",
    y_col="mean_episode_reward",
    xlabel="Time (s)",
    ylabel="Mean Episode Reward",
    title="Training Performance over Time (s)",
    output_path="plots/time_rewards_plot.png"
)
# episode length over time
plot_metric(
    series=agents,
    x_col="time_elapsed",
    y_col="mean_episode_length",
    xlabel="Time (s)",
    ylabel="Mean Episode Length",
    title="Episode Length over Time (s)",
    output_path="plots/time_episode_length_plot.png",
)
# success rate over time
plot_metric(
    series=agents,
    x_col="time_elapsed",
    y_col="success_rate",
    xlabel="Time (s)",
    ylabel="Success Rate",
    title="Success Rate over Time (s)",
    output_path="plots/time_success_rate_plot.png"
)

# BC loss
bc_runs = {
    "BC + PPO": "logs/bc_pretrain(1-*).csv",
    "BC + PPO (Aux Loss)": "logs/bc_pretrain(2-*).csv",
    "BC + DQN": "logs/bc_pretrain(3-*).csv",
    "BC + DQN (Aux Loss)": "logs/bc_pretrain(4-*).csv"
}
plot_metric(
    series=bc_runs,
    x_col="epoch",
    y_col="loss",
    xlabel="Epochs",
    ylabel="Loss",
    title="Behavior Cloning Loss",
    output_path="plots/bc_loss_plot.png",
)

print("Finished Plotting")