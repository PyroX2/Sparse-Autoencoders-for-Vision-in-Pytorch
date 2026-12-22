from abc import ABC, abstractmethod


class BaseTrainer(ABC):
    @abstractmethod
    def train(self, batch_size, epochs): ...
