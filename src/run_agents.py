# PPO agents
from src.agents.base_ppo_agent import BasePPOAgent
from src.agents.bc_ppo_agent import BCPPOAgent
from src.agents.aux_ppo_agent import AuxPPOAgent
# DQN agents
from src.agents.base_dqn_agent import BaseDQNAgent
from src.agents.bc_dqn_agent import BCDQNAgent
from src.agents.aux_dqn_agent import AuxDQNAgent

import argparse

# initialize argument parser
AGENTS = {
    "base_ppo": BasePPOAgent,
    "bc_ppo": BCPPOAgent,
    "aux_ppo": AuxPPOAgent,
    "base_dqn": BaseDQNAgent,
    "bc_dqn": BCDQNAgent,
    "aux_dqn": AuxDQNAgent
}

parser = argparse.ArgumentParser(description="Run specified agents")
parser.add_argument(
    "--agents",
    nargs="+",
    choices=AGENTS.keys(),
    default=["base_ppo"],
    help="Space-separated list of agents to run (e.g., --agents base_ppo bc_ppo)",
)
parser.add_argument(
    "--runs",
    type=int,
    default=3,
    help="Number of runs per agent",
)
parser.add_argument(
    "--timesteps",
    type=int,
    default=1_000_000,
    help="Timesteps for each run",
)
parser.add_argument(
    "--save-freq",
    type=int,
    default=5_000,
    help="How often (in timesteps) performance is recorded",
)

args = parser.parse_args()

# running agents
for agent_name in args.agents:
    agent_class = AGENTS[agent_name]()
    print(f"Running {agent_name}")
    for i in range(1, args.runs + 1):
        agent_class.run(args.timesteps, args.save_freq, n=i)