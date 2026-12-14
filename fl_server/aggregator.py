"""
FedXAI-IDS  —  Byzantine-Robust Model Aggregator
==================================================
Performs coordinate-wise Trimmed Mean aggregation over client updates
to defend against model poisoning and adversarial weight corruptions.
Independent of Flower — works directly on lists of NumPy weight arrays.
"""

import logging
from typing import Dict, List, Tuple, Any
import numpy as np

logger = logging.getLogger("fl_server.aggregator")


class ModelAggregator:
    """
    Byzantine-Robust Coordinate-Wise Trimmed Mean and Weighted Average Aggregator.
    """

    def __init__(self, beta: float = 0.1):
        self.beta = beta

    def aggregate_weights(
        self,
        client_updates: List[Tuple[List[np.ndarray], int]],
    ) -> List[np.ndarray]:
        """
        Aggregates parameter weights using coordinate-wise Trimmed Mean.

        Args:
            client_updates: List of tuples (weights_list, num_samples) per client.

        Returns:
            Aggregated list of NumPy weight arrays matching model state_dict.
        """
        num_clients = len(client_updates)
        if num_clients == 0:
            raise ValueError("No client updates provided for aggregation.")

        if num_clients == 1:
            return [np.copy(w) for w in client_updates[0][0]]

        num_layers = len(client_updates[0][0])
        k = int(np.floor(self.beta * num_clients))
        aggregated_weights = []

        for layer_idx in range(num_layers):
            # Stack layer weights across all clients: shape (num_clients, *layer_shape)
            layer_stack = np.stack(
                [client_updates[c][0][layer_idx] for c in range(num_clients)],
                axis=0,
            )

            if k > 0 and num_clients > 2 * k:
                # Coordinate-wise sort along client dimension
                sorted_layer = np.sort(layer_stack, axis=0)
                # Trim the top k and bottom k extreme values
                trimmed_layer = sorted_layer[k : num_clients - k]
                layer_mean = np.mean(trimmed_layer, axis=0)
            else:
                # Weighted average by number of client training samples
                total_samples = sum(samples for _, samples in client_updates)
                if total_samples > 0:
                    layer_mean = sum(
                        layer_stack[c] * (samples / total_samples)
                        for c, (_, samples) in enumerate(client_updates)
                    )
                else:
                    layer_mean = np.mean(layer_stack, axis=0)

            aggregated_weights.append(layer_mean.astype(layer_stack.dtype))

        return aggregated_weights

    def aggregate_metrics(
        self,
        client_metrics: List[Tuple[Dict[str, Any], int]],
    ) -> Dict[str, float]:
        """
        Computes sample-weighted global metrics across participating clients.
        """
        if not client_metrics:
            return {}

        total_samples = sum(samples for _, samples in client_metrics)
        if total_samples == 0:
            total_samples = len(client_metrics)
            weights = [1.0 / total_samples] * len(client_metrics)
        else:
            weights = [samples / total_samples for _, samples in client_metrics]

        metric_keys = ["train_loss", "train_acc", "test_loss", "accuracy", "precision", "recall", "f1"]
        aggregated = {}

        for key in metric_keys:
            vals = [m[0].get(key) for m in client_metrics if key in m[0] and m[0][key] is not None]
            if len(vals) == len(client_metrics):
                aggregated[key] = float(sum(val * w for val, w in zip(vals, weights)))

        return aggregated
