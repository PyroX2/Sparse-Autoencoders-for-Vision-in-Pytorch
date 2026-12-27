import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from src.configs import ClsDataConfig, ClsTrainConfig, GeneralConfig
from src.dataset import get_dataset_cls
from src.dataset.datasets import ColoredMNISTDatasetBundle
from src.trainer.base import BaseTrainer


class ClsTrainer(BaseTrainer):
    def __init__(
        self,
        general_config: GeneralConfig,
        dataset_config: ClsDataConfig,
        train_config: ClsTrainConfig,
        model: nn.Module,
        loss: nn.Module,
        optimizer: optim.Optimizer,
    ):
        self.device = general_config.device

        self.dataset_config = dataset_config
        self.model = model.to(self.device)
        self.criterion = loss
        self.optimizer = optimizer
        self.train_config = train_config

        self.dataset = None
        self.train_loader = None
        self.val_loader = None
        self.setup_data()

    def train(self):
        train_losses = []
        val_losses = []
        best_weights = self.model.state_dict()
        best_val_loss = float("inf")
        for epoch in range(self.train_config.epochs):
            train_loss = self.train_one_epoch()
            val_loss = self.evaluate()
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            print(
                f"Epoch {epoch + 1}/{self.train_config.epochs}, "
                f"Train Loss: {train_loss:.4f}, Validation Loss: {val_loss:.4f}"
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = self.model.state_dict()

        return train_losses, val_losses, best_weights

    def train_one_epoch(self) -> float:
        if self.train_loader is None:
            raise ValueError(
                "Train dataloader is not configured. Use setup_data() first."
            )

        self.model.train()

        epoch_loss = 0.0
        total_samples = 0
        for train_batch in self.train_loader:
            x, y = train_batch
            x = x.to(self.device)
            y = y.to(self.device)

            self.optimizer.zero_grad()
            output = self.model(x)
            loss = self.criterion(output, y)
            loss.backward()
            self.optimizer.step()
            epoch_loss += loss.item() * x.size(0)
            total_samples += x.size(0)
        return epoch_loss / total_samples

    @torch.no_grad()
    def evaluate(self) -> float:
        if self.val_loader is None:
            raise ValueError(
                "Validation dataloader is not configured. Use setup_data() first."
            )

        self.model.eval()
        total_loss = 0.0
        total_samples = 0

        for val_batch in self.val_loader:
            x, y = val_batch
            x = x.to(self.device)
            y = y.to(self.device)

            output = self.model(x)
            loss = self.criterion(output, y)

            total_loss += loss.item() * x.size(0)
            total_samples += x.size(0)

        avg_loss = total_loss / total_samples
        return avg_loss

    def setup_data(self) -> tuple[DataLoader, DataLoader]:
        dataset_cls = get_dataset_cls(self.dataset_config)
        dataset = dataset_cls()

        if isinstance(dataset, ColoredMNISTDatasetBundle):
            train_dataset = dataset.colored_dataset.train
            val_dataset = dataset.colored_dataset.val
        else:
            train_dataset = dataset.train
            val_dataset = dataset.val

        train_loader = DataLoader(
            train_dataset, batch_size=self.train_config.batch_size, shuffle=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=self.train_config.batch_size, shuffle=False
        )

        self.dataset = dataset
        self.train_loader = train_loader
        self.val_loader = val_loader
