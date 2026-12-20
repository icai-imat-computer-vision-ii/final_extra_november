"""Script to define the cosine distance for the loss function."""

import torch
from torch import nn


class CosineDistance(nn.Module):
    """Class to define the cosine distance."""

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            y_pred: Predicted labels. Dimensions: [batch, channels, height, width].
            y_true: True labels. Dimensions: [batch, channels, height, width].

        Returns:
            Mean cosine distance over valid pixels; zero targets are ignored.
        """

        # ---------------------------
        total_loss = y_pred.sum() * 0.0
        valid_pixels = 0
        batch_size, _, height, width = y_pred.shape

        for batch in range(batch_size):
            for i in range(height):
                for j in range(width):
                    pred = y_pred[batch, :, i, j]
                    target = y_true[batch, :, i, j]
                    target_norm = target.norm()

                    if target_norm.item() == 0:
                        continue

                    denominator = pred.norm().clamp_min(1e-8) * target_norm.clamp_min(1e-8)
                    total_loss = total_loss + (1 - torch.dot(pred, target) / denominator)
                    valid_pixels += 1

        if valid_pixels == 0:
            return total_loss
        return total_loss / valid_pixels
        # ---------------------------


class VectorizedCosineDistance(nn.Module):
    """Class to define the vectorized cosine distance."""

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            y_pred: Predicted labels. Dimensions: [batch, channels, height, width].
            y_true: True labels. Dimensions: [batch, channels, height, width].

        Returns:
            Mean cosine distance over valid pixels; zero targets are ignored.
        """

        # ---------------------------
        pred_norm = y_pred.norm(dim=1)
        target_norm = y_true.norm(dim=1)
        valid = target_norm > 0

        if not valid.any():
            return y_pred.sum() * 0.0

        dot_product = (y_pred * y_true).sum(dim=1)
        denominator = pred_norm.clamp_min(1e-8) * target_norm.clamp_min(1e-8)
        distance = 1 - dot_product[valid] / denominator[valid]
        return distance.mean()
        # ---------------------------
