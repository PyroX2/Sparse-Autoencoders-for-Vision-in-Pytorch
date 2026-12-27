import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.widgets import CheckButtons
from sklearn.decomposition import PCA

from src.dataset.datasets import ColoredMNISTDatasetBundle
from src.models.classifier.models import BaseClsModel


class PCAVisualizer:
    def __init__(self, model: BaseClsModel):
        self.model = model
        self.device = next(model.parameters()).device

    def pca_viz(
        self, dataset: torch.utils.data.Dataset, layer_name: str, split: str = "train"
    ) -> torch.Tensor:
        """
        Visualize PCA of the output from a specific layer in the model.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to process.
            layer_name (str): Name of the layer to get the output from.
        Returns:
            matplotlib.figure.Figure: PCA visualization figure.
            numpy.ndarray: coefficients of the PCA transformation.
        """
        pca = PCA(n_components=2)

        if isinstance(dataset, ColoredMNISTDatasetBundle):
            if split == "train":
                clean_dataset = dataset.clean_dataset.train
                fully_colored_dataset = dataset.fully_colored_dataset.train
                colors_flipped_dataset = dataset.colors_flipped_dataset.train
            elif split == "val":
                clean_dataset = dataset.clean_dataset.val
                fully_colored_dataset = dataset.fully_colored_dataset.val
                colors_flipped_dataset = dataset.colors_flipped_dataset.val
            elif split == "test":
                clean_dataset = dataset.clean_dataset.test
                fully_colored_dataset = dataset.fully_colored_dataset.test
                colors_flipped_dataset = dataset.colors_flipped_dataset.test
            else:
                raise ValueError(
                    f"Invalid split '{split}'. Choose from 'train', 'val', or 'test'."
                )

            clean_x, clean_y = self._get_embeddings_and_labels(
                clean_dataset, layer_name
            )
            fully_colored_x, fully_colored_y = self._get_embeddings_and_labels(
                fully_colored_dataset, layer_name
            )
            colors_flipped_x, colors_flipped_y = self._get_embeddings_and_labels(
                colors_flipped_dataset, layer_name
            )

            x = torch.cat([clean_x, fully_colored_x, colors_flipped_x], dim=0).numpy()
            y = torch.cat([clean_y, fully_colored_y, colors_flipped_y], dim=0).numpy()

            pca.fit(x)

            ### Cell generated
            marker_size = 35

            datasets = [
                ("Clean", clean_x, clean_y, "o", 0.75),
                (
                    "Fully colored",
                    fully_colored_x,
                    fully_colored_y,
                    "s",
                    1.0,
                ),
                (
                    "Colors flipped",
                    colors_flipped_x,
                    colors_flipped_y,
                    "^",
                    1.3,
                ),
            ]

            base_colors = plt.get_cmap("tab10").colors

            fig, ax = plt.subplots(figsize=(12, 9))
            fig.subplots_adjust(right=0.78)

            dataset_artists = []

            for dataset_name, hidden_array, labels, marker, brightness in datasets:
                transformed = pca.transform(hidden_array)
                labels = np.asarray(labels)

                artists = []

                for class_id in range(10):
                    mask = labels == class_id

                    scatter = ax.scatter(
                        transformed[mask, 0],
                        transformed[mask, 1],
                        color=base_colors[class_id],
                        marker=marker,
                        alpha=0.65,
                        s=marker_size,
                    )

                    artists.append(scatter)

                dataset_artists.append(artists)

            ax.set_title("PCA Visualization of Hidden Representations - All Datasets")
            ax.set_xlabel("Principal Component 1")
            ax.set_ylabel("Principal Component 2")
            ax.grid(alpha=0.2)

            class_handles = [
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor=base_colors[class_id],
                    markersize=8,
                    label=f"Class {class_id}",
                )
                for class_id in range(10)
            ]

            dataset_handles = [
                Line2D(
                    [0],
                    [0],
                    marker=marker,
                    color="black",
                    linestyle="None",
                    markersize=8,
                    label=name,
                )
                for name, _, _, marker, _ in datasets
            ]

            class_legend = ax.legend(
                handles=class_handles,
                title="Classes",
                loc="upper left",
                bbox_to_anchor=(1.02, 1),
            )

            ax.add_artist(class_legend)

            ax.legend(
                handles=dataset_handles,
                title="Datasets",
                loc="lower left",
                bbox_to_anchor=(1.02, 0),
            )

            toggle_ax = fig.add_axes([0.80, 0.35, 0.18, 0.18])
            toggle = CheckButtons(
                toggle_ax,
                [dataset[0] for dataset in datasets],
                [True] * len(datasets),
            )

            def toggle_dataset(label):
                dataset_index = [dataset[0] for dataset in datasets].index(label)

                for artist in dataset_artists[dataset_index]:
                    artist.set_visible(not artist.get_visible())

                fig.canvas.draw_idle()

            toggle.on_clicked(toggle_dataset)

            return fig, pca.components_
        else:
            x, y = self._get_embeddings_and_labels(dataset, layer_name)

    def _get_embeddings_and_labels(
        self, dataset: torch.utils.data.Dataset, layer_name: str
    ):
        """
        Get the embeddings and labels from a specific layer in the model.

        Args:
            dataset (torch.utils.data.Dataset): Dataset to process.
            layer_name (str): Name of the layer to get the output from.
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Embeddings and labels from the specified layer.
        """
        embed_list = []
        target_list = []
        for x, y in dataset:
            x = x.to(self.device).unsqueeze(0)  # Add batch dimension
            y = y.to(self.device).unsqueeze(0)  # Add batch dimension
            hidden = self.model.get_output_from_layer(x, layer_name)
            embed_list.extend(hidden.cpu().detach().tolist())
            target_list.extend(y.cpu().detach().tolist())
        return torch.tensor(embed_list), torch.tensor(target_list)
