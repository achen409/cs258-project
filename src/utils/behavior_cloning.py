import numpy as np
import torch
import torch.nn.functional as F

import csv

OBS_KEYS = ("player", "actions", "history_valid", "grid", "context")

def behavior_clone_ppo(model, dataset_path, epochs=400, batch_size=64, lr=1e-3, path="logs/bc.csv", record=False, debug=True):
    with np.load(dataset_path) as data:
        observations = {
            key: torch.as_tensor(data[f"obs_{key}"], device=model.device)
            for key in OBS_KEYS
        }
        targets = torch.as_tensor(
            data["actions"], dtype=torch.float32, device=model.device
        )

    policy = model.policy
    policy.set_training_mode(True)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    count = targets.shape[0]

    history = []

    for epoch in range(epochs):
        order = torch.randperm(count, device=model.device)
        losses = []

        for start in range(0, count, batch_size):
            idx = order[start:start + batch_size]
            batch = {key: value[idx] for key, value in observations.items()}

            logits = policy.get_distribution(batch).distribution.logits
            loss = F.binary_cross_entropy_with_logits(logits, targets[idx])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        if debug and epoch % 20 == 0:
            print(f"BC epoch {epoch}: loss={np.mean(losses):.5f}")

        # store epoch and losses in csv file
        if record:
            history.append((epoch, np.mean(losses)))

    # write losses to csv
    if record:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "loss"])
            writer.writerows(history)

    policy.set_training_mode(False)

def behavior_clone_dqn(model, dataset_path, action_vectors, epochs=400, batch_size=64, lr=1e-3, path="logs/bc.csv", record=False, debug=True):
    with np.load(dataset_path) as data:
        observations = {
            key: torch.as_tensor(data[f"obs_{key}"], device=model.device)
            for key in OBS_KEYS
        }
        expert_actions = data["actions"]

    # map expert multibinary actions to discrete DQN actions
    action_lookup = {
        tuple(np.flatnonzero(a)): i
        for i, a in enumerate(action_vectors)
    }

    labels = []
    for frame, action in enumerate(expert_actions):
        key = tuple(np.flatnonzero(action))
        if key not in action_lookup:
            raise ValueError(
                f"Demo frame {frame}: action {key} is not in the DQN action space. "
                "Increase max_inputs or adjust the demonstrations."
            )
        labels.append(action_lookup[key])

    targets = torch.as_tensor(labels, dtype=torch.long, device=model.device)

    policy = model.policy
    policy.set_training_mode(True)

    optimizer = torch.optim.Adam(policy.q_net.parameters(), lr=lr)
    count = len(targets)
    history = []

    for epoch in range(epochs):
        order = torch.randperm(count, device=model.device)
        losses = []

        for start in range(0, count, batch_size):
            idx = order[start:start+batch_size]
            batch = {key: value[idx] for key, value in observations.items()}

            q_values = policy.q_net(batch)
            loss = F.cross_entropy(q_values, targets[idx])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        avg_loss = np.mean(losses)

        if debug and epoch % 20 == 0:
            print(f"BC epoch {epoch}: loss={avg_loss:.5f}")

        if record:
            history.append((epoch, avg_loss))

    if record:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "loss"])
            writer.writerows(history)

    policy.set_training_mode(False)

    policy.q_net_target.load_state_dict(policy.q_net.state_dict())