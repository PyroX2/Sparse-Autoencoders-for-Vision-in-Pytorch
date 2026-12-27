import torch
import tqdm
from torch import nn
from torch.utils import data

from src.models.classifier.models import BaseClsModel


@torch.no_grad()
def generate_sae_dataset(
    model: BaseClsModel,
    dataset: data.Dataset,
    layer_name: str,
    sae_input_shape: int = 16,
) -> data.TensorDataset:
    """
    Function for generating SAE dataset based on a model and a dataset.
    Uses model's last layer input as a reconstruction target for SAE.

    Args:
            model: Model which embeddings are to be extracted.
            dataset: Dataset with input images to be encoded by the model.

    Returns:
            data.TensorDataset: SAE dataset with encoded images.
    """
    sae_dataset = torch.empty(len(dataset), sae_input_shape)

    device = next(model.parameters()).device

    idx = 0
    for inputs, targets in tqdm.tqdm(dataset):
        inputs = inputs.to(device)
        inputs = inputs.unsqueeze(0)
        outputs = model.get_output_from_layer(inputs, layer_name=layer_name).squeeze()
        sae_dataset[idx] = outputs
        idx += 1

    return data.TensorDataset(sae_dataset)
