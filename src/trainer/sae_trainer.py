import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from src.trainer.base import BaseTrainer


class SaeTrainer(BaseTrainer):
    def __init__(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        model: nn.Module,
        loss: nn.Module,
        optimizer: optim.Optimizer,
        device: str = "cpu",
        epochs: int = 10,
    ):
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.model = model.to(device)
        self.criterion = loss
        self.optimizer = optimizer
        self.device = device
        self.epochs = epochs

    def train(self):
        train_losses = []
        val_losses = []
        for epoch in range(self.epochs):
            train_loss = self.train_one_epoch()
            val_loss = self.evaluate()
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            print(
                f"Epoch {epoch + 1}/{self.epochs}, "
                f"Train Loss: {train_loss:.4f}, Validation Loss: {val_loss:.4f}"
            )
        return train_losses, val_losses

    def train_one_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        total_samples = 0

        for batch in self.train_loader:
            inputs = batch[0] if isinstance(batch, (list, tuple)) else batch
            inputs = inputs.to(self.device)

            self.optimizer.zero_grad()
            output, hidden = self.model(inputs)
            target = inputs.unsqueeze(1) if output.ndim == 3 else inputs
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            total_samples += inputs.size(0)

        return total_loss / max(total_samples, 1)

    @torch.no_grad()
    def evaluate(self, val_loader=None) -> float:
        self.model.eval()
        total_loss = 0.0
        total_samples = 0

        if val_loader is None:
            val_loader = self.val_loader

        for batch in val_loader:
            inputs = batch[0] if isinstance(batch, (list, tuple)) else batch
            inputs = inputs.to(self.device)

            output, hidden = self.model(inputs)
            target = inputs.unsqueeze(1) if output.ndim == 3 else inputs
            loss = self.criterion(output, target)

            total_loss += loss.item() * inputs.size(0)
            total_samples += inputs.size(0)

        return total_loss / max(total_samples, 1)

    def setup_data(self):
        # This method can be implemented to set up data loaders if needed.
        pass
