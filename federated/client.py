import copy
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


class HospitalClient:
    def __init__(self, node_name, volumes, labels, batch_size=2, device="cpu"):
        self.node_name = node_name
        self.num_samples = len(labels)
        self.device = device
        dataset = TensorDataset(
            torch.tensor(volumes, dtype=torch.float32),
            torch.tensor(labels, dtype=torch.long),
        )
        self.loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        self.criterion = nn.CrossEntropyLoss()

    def train_local(self, global_model, local_epochs=2, lr=1e-4, mu=0.0):
        """
        Trains locally with optional FedProx proximal term (mu > 0) to prevent non-IID drift.
        """
        local_model = copy.deepcopy(global_model).to(self.device)
        global_params = [p.clone().detach() for p in global_model.parameters()]
        local_model.train()
        optimizer = torch.optim.AdamW(local_model.parameters(), lr=lr, weight_decay=1e-4)

        epoch_loss = 0.0
        for _ in range(local_epochs):
            running_loss = 0.0
            for x_batch, y_batch in self.loader:
                x_batch, y_batch = x_batch.to(self.device), y_batch.to(self.device)
                optimizer.zero_grad()
                out = local_model(x_batch)
                loss = self.criterion(out, y_batch)

                # FedProx proximal regularization
                if mu > 0.0:
                    prox_term = 0.0
                    for lp, gp in zip(local_model.parameters(), global_params):
                        prox_term += torch.sum((lp - gp) ** 2)
                    loss = loss + (mu / 2.0) * prox_term

                loss.backward()
                optimizer.step()
                running_loss += loss.item() * x_batch.size(0)
            epoch_loss = running_loss / max(1, self.num_samples)

        return local_model.state_dict(), self.num_samples, epoch_loss