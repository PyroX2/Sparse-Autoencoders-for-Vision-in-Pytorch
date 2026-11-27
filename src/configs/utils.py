import yaml
from src.configs.general_config import GeneralConfig
from src.configs.model_config import ModelConfig
from src.configs.data_config import ClsDataConfig


def read_general_config(path: str):
    with open(path, "r") as f:
        general_dict = yaml.safe_load(f)

    return GeneralConfig(**general_dict)


def read_model_config(path: str):
    with open(path, "r") as f:
        model_dict = yaml.safe_load(f)

    return ModelConfig(**model_dict)


def read_data_config(path: str):
    with open(path, "r") as f:
        data_dict = yaml.safe_load(f)

    return ClsDataConfig(**data_dict)
