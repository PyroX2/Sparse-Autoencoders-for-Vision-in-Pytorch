from pydantic import BaseModel, Field


class GeneralConfig(BaseModel):
    project_name: str = Field()
    device: str = Field(
        default="cpu", description="Device to use for training ('cuda', 'mps' or 'cpu')"
    )
