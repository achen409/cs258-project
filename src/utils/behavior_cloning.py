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

def behavior_clone_dqn(model, dataset_path, epochs=400, batch_size=64, lr=1e-3, path="logs/bc.csv", record=False, debug=True):
    pass