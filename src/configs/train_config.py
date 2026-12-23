from pydantic import BaseModel, Field


class ClsTrainConfig(BaseModel):
    batch_size: int = Field(default=32, description="Batch size for training")
    epochs: int = Field(default=10, description="Number of epochs for training")


class SaeTrainConfig(BaseModel):
    batch_size: int = Field(default=32, description="Batch size for training")
    epochs: int = Field(default=10, description="Number of epochs for training")
