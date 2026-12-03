"""PyTorch port of the parts of src/losses.py used so far (projected-bayes)."""
import torch


def sse_loss(preds: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Sum of squared errors."""
    residual = preds - y
    return torch.sum(residual ** 2)
