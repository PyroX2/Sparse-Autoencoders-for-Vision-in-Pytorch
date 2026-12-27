from pydantic import BaseModel, Field


class ClsModelConfig(BaseModel):
    type: str = Field(default="mlp", description="Type of classifier model.")
    n_outputs: int = Field(default=10, description="Number of model output neurons.")
    lr: float = Field(
        default=1e-03, description="Classifier model training learning rate."
    )
    batch_size: int = Field(
        default=16, description="Classifier model training batch size."
    )
    epochs: int = Field(default=10, description="Number of classifier training epochs.")


class SaeModelConfig(BaseModel):
    sae_type: str = Field(default="l1", description="Type of SAE model.")
    lr: float = Field(default=1e-03, description="SAE model training learning rate.")
    batch_size: int = Field(default=16, description="SAE model training batch size.")
    epochs: int = Field(default=10, description="Number of SAE training epochs.")
    sae_input_layer: str = Field(
        default="linear_02",
        description="Name of classifier layer which activations will be used as SAE inputs.",
    )
    input_shape: int | None = Field(
        default=None, description="SAE input/output dimension."
    )
    n_inputs: int | None = Field(default=None, description="SAE input dimension.")
    n_hidden: int = Field(default=256, description="SAE hidden dimension.")
    topk: int = Field(
        default=2, description="Number of SAE features activated by TopK variants."
    )
    expansion_factors: list[float] = Field(
        default_factory=lambda: [0.25, 2.0, 4.0],
        description="Expansion factors for the Matryoshka SAE.",
    )


class TrimmedClsModelConfig(BaseModel):
    method: str = Field()


class ModelConfig(BaseModel):
    cls_model: ClsModelConfig = Field()
    sae_model: SaeModelConfig = Field()
    trimmed_cls_model: TrimmedClsModelConfig = Field()

    @classmethod
    def from_dict(cls, model_dict: dict):
        return cls(**model_dict)
