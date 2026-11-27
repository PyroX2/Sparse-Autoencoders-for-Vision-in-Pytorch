from torch import nn, optim

from src.configs import ClsDataConfig
from src.dataset import get_dataset_cls


class ClsTrainer:
    def __init__(
        self,
        dataset_config: ClsDataConfig,
        model: nn.Module,
        loss: nn.Module,
        optimizer: optim.Optimizer,
    ):
        self.dataset = self._create_dataset(dataset_config)

    def train(self, batch_size, epochs):
        pass

    def create_dataset(self, dataset_config: ClsDataConfig):
        dataset_cls = get_dataset_cls(dataset_config)
