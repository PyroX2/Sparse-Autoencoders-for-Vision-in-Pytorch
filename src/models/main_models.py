import torch
from torch import nn

from src.configs.model_config import ClsModelConfig, SaeModelConfig
from src.models.model_registry import classifier_models_registry, sae_models_registry


class ClsModel:
    @staticmethod
    def from_config(model_config: ClsModelConfig):
        model_id = model_config.type

        if model_id.lower() in classifier_models_registry:
            model_cls = classifier_models_registry[model_id.lower()]
        else:
            raise ValueError(
                f"{model_id} is not recognized as valid classifier model type. Valid ids are: {classifier_models_registry.keys()}"
            )

        return model_cls(n_outputs=model_config.n_outputs)


class SaeModel:
    @staticmethod
    def from_config(model_config: SaeModelConfig, n_inputs: int | None):
        model_id = model_config.sae_type.lower()
        if model_id not in sae_models_registry:
            raise ValueError(
                f"{model_id} is not recognized as valid SAE model type. Valid ids are: {sae_models_registry.keys()}"
            )

        resolved_n_inputs = n_inputs or model_config.n_inputs
        if resolved_n_inputs is None:
            raise ValueError("n_inputs must be provided to construct an SAE model")

        model_cls = sae_models_registry[model_id]
        if model_id == "l1":
            return model_cls(resolved_n_inputs, model_config.n_hidden)
        if model_id == "matryoshka":
            return model_cls(
                resolved_n_inputs,
                model_config.expansion_factors,
                model_config.topk,
            )
        return model_cls(
            resolved_n_inputs,
            model_config.n_hidden,
            topk=model_config.topk,
        )
