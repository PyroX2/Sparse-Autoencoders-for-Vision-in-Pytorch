from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch
from torch import nn

from src.models.classifier.blocks import TransformerBlock


class BaseClsModel(nn.Module, ABC):
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def get_output_from_layer(self, x: torch.Tensor, layer_name: str) -> torch.Tensor:
        pass

    @abstractmethod
    def forward_from_layer(self, x: torch.Tensor, layer_name: str) -> torch.Tensor:
        pass


class MLP(BaseClsModel):
    def __init__(self, n_outputs: int = 10) -> None:
        super().__init__()
        self.fc = nn.Sequential()
        self.fc.add_module("flatten", nn.Flatten())
        self.fc.add_module("linear_01", nn.Linear(3 * 784, 512))
        self.fc.add_module("tanh_01", nn.Tanh())
        self.fc.add_module("linear_02", nn.Linear(512, 64))
        self.fc.add_module("tanh_02", nn.Tanh())
        self.fc.add_module("linear_03", nn.Linear(64, 8))
        self.fc.add_module("tanh_03", nn.Tanh())
        self.fc.add_module("output", nn.Linear(8, n_outputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)

    def get_output_from_layer(self, x: torch.Tensor, layer_name: str) -> torch.Tensor:
        """
        Get the output from a specific layer in the model.

        Args:
            x (torch.Tensor): Input tensor.
            layer_name (str): Name of the layer to get the output from.
        Returns:
            torch.Tensor: Output from the specified layer.
        """
        for name, layer in self.fc.named_children():
            x = layer(x)
            if name == layer_name:
                return x
        raise ValueError(f"Layer {layer_name} not found in the model.")

    def forward_from_layer(self, x: torch.Tensor, layer_name: str) -> torch.Tensor:
        found_layer = False
        for name, layer in self.fc.named_children():
            if found_layer:
                x = layer(x)
            elif name == layer_name:
                found_layer = True
        if not found_layer:
            raise ValueError(f"Layer {layer_name} not found in the model.")
        return x


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        raise NotImplementedError("CNN model class is not implemented.")


class ViT(BaseClsModel):
    def __init__(
        self,
        input_size: int = 28,
        d_model: int = 64,
        n_heads: int = 8,
        patch_size: int = 4,
        n_outputs: int = 10,
    ):
        super().__init__()
        if input_size % patch_size != 0:
            raise ValueError(
                f"Input size ({input_size}) must be divisible by patch size ({patch_size})."
            )

        # Learnable position embeddings for the patches
        self.patch_size = patch_size
        self.d_model = d_model

        self.position_embedding = nn.Parameter(
            torch.randn(1, (input_size // patch_size) ** 2, d_model)
        )

        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        self.patch_to_embedding = nn.Linear(patch_size * patch_size * 3, d_model)

        self.unfold = nn.Unfold(kernel_size=patch_size, stride=patch_size)

        self.transformer_block1 = TransformerBlock(
            embed_dim=d_model, n_heads=n_heads, d_k=d_model // n_heads
        )
        self.transformer_block2 = TransformerBlock(
            embed_dim=d_model, n_heads=n_heads, d_k=d_model // n_heads
        )
        self.fc_out = nn.Linear(d_model, n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]

        x = self.patchify(x)
        x = self.patch_to_embedding(x)
        x = x + self.position_embedding

        # Prepend CLS token
        x = torch.concat([self.cls_token.repeat(batch_size, 1, 1), x], dim=1)

        x = self.transformer_block1(x)
        x = self.transformer_block2(x)

        cls_output = x[:, 0]
        return self.fc_out(cls_output)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """
        Converts an image into patches.
        Args:
            x (torch.Tensor): Input image tensor of shape (batch_size, channels, height, width).
        Returns:
            torch.Tensor: Patches tensor of shape (batch_size, num_patches, patch_dim).
        """
        patches = self.unfold(x)
        patches = patches.permute(0, 2, 1)  # (batch_size, num_patches, patch_dim)
        return patches

    def img_from_patches(self, patches: torch.Tensor) -> torch.Tensor:
        """
        Reconstructs the original image from the patches.
        Args:
            patches (torch.Tensor): Tensor of shape (batch_size, num_patches, patch_dim).
        Returns:
            torch.Tensor: Reconstructed image of shape (batch_size, channels, height, width).
        """
        batch_size, num_patches, patch_dim = patches.shape
        channels = patch_dim // (self.patch_size * self.patch_size)
        height = width = int(num_patches**0.5) * self.patch_size
        n_h = n_w = int(num_patches**0.5)

        x = patches.reshape(batch_size, n_h, n_w, channels, height, width)
        x = x.permute(0, 3, 1, 4, 2, 5)
        return x.reshape(batch_size, channels, height, width)

    def get_output_from_layer(self, x: torch.Tensor, layer_name: str) -> torch.Tensor:
        batch_size = x.shape[0]

        x = self.patchify(x)
        x = self.patch_to_embedding(x)
        x = x + self.position_embedding

        # Prepend CLS token
        x = torch.concat([self.cls_token.repeat(batch_size, 1, 1), x], dim=1)

        if layer_name == "transformer_block1":
            x = self.transformer_block1(x)
            return x
        elif layer_name == "transformer_block2":
            x = self.transformer_block1(x)
            x = self.transformer_block2(x)
            return x
        elif layer_name == "fc_out":
            x = self.transformer_block1(x)
            x = self.transformer_block2(x)
            cls_output = x[:, 0]
            return self.fc_out(cls_output)
        else:
            raise ValueError(f"Layer {layer_name} not found in the model.")

    def forward_from_layer(self, x: torch.Tensor, layer_name: str) -> torch.Tensor:
        if layer_name == "fc_out":
            return x
        if layer_name == "transformer_block1":
            x = self.transformer_block2(x)
        elif layer_name != "transformer_block2":
            raise ValueError(f"Layer {layer_name} not found in the model.")

        cls_output = x[:, 0]
        return self.fc_out(cls_output)


class TrimmedClsModel(nn.Module):
    def __init__(
        self,
        cls_model: BaseClsModel,
        sae_model: nn.Module,
        neurons_to_kill: Sequence[int] | None = None,
        sae_features_layer: str = "linear_03",
        steering_weights: float | Sequence[float] = 0.5,
    ) -> None:
        super().__init__()
        self.cls_model = cls_model
        self.sae_model = sae_model
        self.sae_features_layer = sae_features_layer

        neuron_indices = torch.as_tensor(
            [] if neurons_to_kill is None else neurons_to_kill,
            dtype=torch.long,
            device=self.sae_model.weights.device,
        )
        self.register_buffer("neurons_to_kill", neuron_indices)

        weights = torch.as_tensor(
            steering_weights,
            dtype=self.sae_model.weights.dtype,
            device=self.sae_model.weights.device,
        )
        if weights.ndim == 0:
            weights = weights.expand(neuron_indices.numel())
        else:
            weights = weights.reshape(-1)
            if weights.numel() != neuron_indices.numel():
                raise ValueError(
                    "steering_weights must be a scalar or have one value per "
                    "selected neuron."
                )

        steering_vector = torch.zeros(
            (self.sae_model.hidden_dim, 1),
            dtype=self.sae_model.weights.dtype,
            device=self.sae_model.weights.device,
        )
        steering_vector[neuron_indices] = weights.unsqueeze(-1)
        self.register_buffer("steering_weights", steering_vector)

    @property
    def steering_matrix(self) -> torch.Tensor:
        return self.sae_model.weights.T * self.steering_weights

    def forward(
        self, x: torch.Tensor, return_topk_indices: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embedding = self.cls_model.get_output_from_layer(x, self.sae_features_layer)
        init_hidden = self.sae_model.encode(embedding)

        topk = getattr(self.sae_model, "topk", 0)
        if not isinstance(topk, int):
            raise TypeError("The SAE topk value must be an integer.")

        if topk > 0:
            _, init_indices = torch.topk(init_hidden, topk, dim=-1)
            modification_vector = self.steering_matrix[init_indices].sum(dim=-2)
            modified_embedding = embedding - modification_vector
            post_hidden = self.sae_model.encode(modified_embedding)
        else:
            modified_embedding = embedding
            post_hidden = init_hidden

        cls_output = self.cls_model.forward_from_layer(
            modified_embedding, self.sae_features_layer
        )
        if return_topk_indices:
            return cls_output, init_hidden, post_hidden
        return cls_output
