import os
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from core.model import DenseNet121_3D
from core.dataset import PancreasMRIDataset, load_manifest_splits
from core.evaluate import compute_clinical_metrics
from federated.server import fedavg_aggregate


def train_node(global_model, loader, epochs, lr, device):
    local_model = copy.deepcopy(global_model).to(device)
    local_model.train()
    optimizer = torch.optim.AdamW(local_model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    total_samples = len(loader.dataset)
    last_loss = 0.0

    for _ in range(epochs):
        running_loss = 0.0
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = local_model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * x_batch.size(0)
        last_loss = running_loss / max(1, total_samples)

    return local_model.state_dict(), total_samples, last_loss


@torch.no_grad()
def evaluate_global(model, val_loader, device):
    model.eval()
    all_targets = []
    all_probs = []
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0

    for x_batch, y_batch in val_loader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        probs = F.softmax(logits, dim=1)

        total_loss += loss.item() * x_batch.size(0)
        all_targets.extend(y_batch.cpu().numpy().tolist())
        all_probs.extend(probs.cpu().numpy().tolist())

    avg_loss = total_loss / max(1, len(val_loader.dataset))
    metrics = compute_clinical_metrics(all_targets, all_probs)
    return avg_loss, metrics


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[PanFed-X] Running Federated Training on device: {device}")

    hospital_groups, val_records = load_manifest_splits("data/manifest.csv")
    client_loaders = {
        hosp: DataLoader(PancreasMRIDataset(recs), batch_size=2, shuffle=True)
        for hosp, recs in hospital_groups.items()
    }
    val_loader = DataLoader(PancreasMRIDataset(val_records), batch_size=2, shuffle=False)

    global_model = DenseNet121_3D(in_channels=1, num_classes=3).to(device)
    phase1_ckpt = "models/best_densenet121.pth"
    if os.path.exists(phase1_ckpt):
        global_model.load_state_dict(torch.load(phase1_ckpt, map_location=device), strict=False)
        print(f"[PanFed-X] Initialized global model from {phase1_ckpt}")

    rounds = 10
    local_epochs = 2
    best_auroc = -1.0
    os.makedirs("models", exist_ok=True)

    for r in range(1, rounds + 1):
        updates = []
        client_losses = []

        for hosp, loader in client_loaders.items():
            state_dict, n_k, loss = train_node(global_model, loader, local_epochs, lr=1e-4, device=device)
            updates.append((state_dict, n_k))
            client_losses.append(loss)
            print(f"  -> {hosp} (n={n_k}) | Local Loss: {loss:.4f}")

        global_model.load_state_dict(fedavg_aggregate(updates))
        val_loss, metrics = evaluate_global(global_model, val_loader, device)

        print(
            f"[Round {r}/{rounds}] Train Loss: {np.mean(client_losses):.4f} | "
            f"Val Loss: {val_loss:.4f} | AUROC: {metrics['Macro AUROC']} | "
            f"Kappa: {metrics[\"Cohen's Kappa\"]}"
        )

        if metrics["Macro AUROC"] >= best_auroc:
            best_auroc = metrics["Macro AUROC"]
            torch.save(global_model.state_dict(), "models/fed_global_densenet121.pth")
            print("  [*] Saved updated best global model -> models/fed_global_densenet121.pth")


if __name__ == "__main__":
    main()