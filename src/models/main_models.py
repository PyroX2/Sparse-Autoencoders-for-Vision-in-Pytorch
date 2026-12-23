import torch
from torch import nn

from src.configs.model_config import ClsModelConfig, ModelConfig, SaeModelConfig
from src.models.model_registry import classifier_models_registry, sae_models_registry


class ClsModel(nn.Module):
    def __init__(self, model_config: ClsModelConfig):
        super().__init__()
        self.model_config = model_config
        self.model = self._resolve_model()

    def _resolve_model(self):
        model_id = self.model_config.type

        if model_id.lower() in classifier_models_registry:
            model_cls = classifier_models_registry[model_id.lower()]
        else:
            raise ValueError(
                f"{model_id} is not recognized as valid classifier model type. Valid ids are: {classifier_models_registry.keys()}"
            )

        return model_cls(n_outputs=self.model_config.n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class SaeModel(nn.Module):
    def __init__(
        self,
        model_config: SaeModelConfig,
        n_inputs: int | None = None,
    ):
        super().__init__()
        self.model_config = model_config
        self.model = self._resolve_model(n_inputs)

    def _resolve_model(self, n_inputs: int | None):
        model_id = self.model_config.sae_type.lower()
        if model_id not in sae_models_registry:
            raise ValueError(
                f"{model_id} is not recognized as valid SAE model type. Valid ids are: {sae_models_registry.keys()}"
            )

        resolved_n_inputs = n_inputs or self.model_config.n_inputs
        if resolved_n_inputs is None:
            raise ValueError("n_inputs must be provided to construct an SAE model")

        model_cls = sae_models_registry[model_id]
        if model_id == "l1":
            return model_cls(resolved_n_inputs, self.model_config.n_hidden)
        if model_id == "matryoshka":
            return model_cls(
                resolved_n_inputs,
                self.model_config.expansion_factors,
                self.model_config.topk,
            )
        return model_cls(
            resolved_n_inputs,
            self.model_config.n_hidden,
            topk=self.model_config.topk,
        )

    @classmethod
    def from_config(cls, model_config: SaeModelConfig, n_inputs: int | None = None):
        return cls(model_config, n_inputs=n_inputs)

    def forward(self, x: torch.Tensor):
        return self.model(x)
