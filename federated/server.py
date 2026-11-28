import os
import torch
import numpy as np
from core.model import DenseNet121_3D
from federated.client import HospitalClient


def aggregate_weights(client_updates, dp_noise_std=0.0):
    """
    Aggregates client weights via weighted averaging with optional Differential Privacy noise.
    """
    total_samples = sum(n_k for _, n_k in client_updates)
    global_state = {}

    for key in client_updates[0][0].keys():
        weighted_sum = torch.zeros_like(client_updates[0][0][key], dtype=torch.float32)
        for state_dict, n_k in client_updates:
            weighted_sum += state_dict[key].float() * (n_k / total_samples)

        if dp_noise_std > 0.0 and weighted_sum.is_floating_point():
            noise = torch.normal(mean=0.0, std=dp_noise_std, size=weighted_sum.shape, device=weighted_sum.device)
            weighted_sum += noise

        global_state[key] = weighted_sum.type_as(client_updates[0][0][key])
    return global_state


def run_federated_simulation(
    rounds=4,
    local_epochs=1,
    strategy="FedProx",
    mu=0.01,
    dp_epsilon=2.0,
    enable_dp=True,
    save_path="models/fed_global_densenet121.pth",
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    global_model = DenseNet121_3D(in_channels=2, num_classes=3).to(device)

    rng = np.random.default_rng(42)
    clients = [
        HospitalClient("Hospital Alpha (Node A)", rng.normal(0, 1, (4, 2, 64, 128, 128)), [0, 0, 1, 2], device=device),
        HospitalClient("Hospital Beta (Node B)", rng.normal(0, 1, (4, 2, 64, 128, 128)), [1, 1, 2, 0], device=device),
        HospitalClient("Hospital Gamma (Node C)", rng.normal(0, 1, (4, 2, 64, 128, 128)), [2, 2, 1, 0], device=device),
    ]

    prox_mu = mu if strategy == "FedProx" else 0.0
    noise_std = (0.002 / max(0.5, dp_epsilon)) if enable_dp else 0.0

    history = []
    for r in range(1, rounds + 1):
        updates = []
        losses = []
        for client in clients:
            sd, n_k, loss = client.train_local(global_model, local_epochs=local_epochs, mu=prox_mu)
            updates.append((sd, n_k))
            losses.append(loss)

        global_model.load_state_dict(aggregate_weights(updates, dp_noise_std=noise_std))
        avg_loss = round(float(np.mean(losses)), 4)
        history.append({"Round": r, "Strategy": strategy, "Global Loss": avg_loss, "DP Noise Std": round(noise_std, 5)})

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(global_model.state_dict(), save_path)
    return global_model, history