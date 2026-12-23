from abc import ABC, abstractmethod


class BaseTrainer(ABC):
    @abstractmethod
    def train(self): ...

    @abstractmethod
    def train_one_epoch(self): ...

    @abstractmethod
    def evaluate(self): ...

    @abstractmethod
    def setup_data(self): ...
