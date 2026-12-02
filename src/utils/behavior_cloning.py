import numpy as np
import torch as th
import torch.nn.functional as F

OBS_KEYS = ("player", "actions", "history_valid", "grid", "context")

def behavior_clone(model, dataset_path, epochs=400, batch_size=64, lr=1e-3):
    with np.load(dataset_path) as data:
        observations = {
            key: th.as_tensor(data[f"obs_{key}"], device=model.device)
            for key in OBS_KEYS
        }
        targets = th.as_tensor(
            data["actions"], dtype=th.float32, device=model.device
        )

    policy = model.policy
    policy.set_training_mode(True)
    optimizer = th.optim.Adam(policy.parameters(), lr=lr)

    count = targets.shape[0]

    for epoch in range(epochs):
        order = th.randperm(count, device=model.device)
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

        if epoch % 20 == 0:
            print(f"BC epoch {epoch}: loss={np.mean(losses):.5f}")

    policy.set_training_mode(False)