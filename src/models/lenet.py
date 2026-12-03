"""PyTorch port of src/models/lenet.py (projected-bayes).

conv(6, 5x5, valid) -> act -> maxpool 2 -> conv(16, 5x5, valid) -> act ->
maxpool 2 -> flatten -> dense 120 -> act -> dense 84 -> act -> dense out.
44,426 parameters for 28x28x1 inputs and 10 classes.

Layout note: the Flax model takes images as (B, H, W, C) and transposes to
(B, C, H, W) right before flattening. PyTorch is channel-first throughout, so
images here are (B, 1, 28, 28) and the flattened features come out in the
same order as in the original.

Initialisation matches Flax's defaults (LeCun normal weights, zero biases).
"""
import math

import torch
from torch import nn

_TRUNC_STD_CORRECTION = 0.87962566103423978


def _lecun_normal_(weight: torch.Tensor) -> None:
    fan_in = weight[0].numel()                      # in_features, or in_channels*kh*kw
    std = math.sqrt(1.0 / fan_in) / _TRUNC_STD_CORRECTION
    nn.init.trunc_normal_(weight, mean=0.0, std=std, a=-2 * std, b=2 * std)


class LeNet(nn.Module):
    def __init__(self, output_dim: int = 10, activation: str = "tanh"):
        super().__init__()
        self.activation = activation
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=0)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0)
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, output_dim)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                _lecun_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def act_fun(self, x):
        if self.activation == "tanh":
            return torch.tanh(x)
        if self.activation == "relu":
            return torch.relu(x)
        raise ValueError(f"Unknown activation {self.activation}")

    def forward(self, x):
        x = self.act_fun(self.conv1(x))
        x = nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = self.act_fun(self.conv2(x))
        x = nn.functional.max_pool2d(x, kernel_size=2, stride=2)
        x = x.reshape(x.shape[0], -1)
        x = self.act_fun(self.fc1(x))
        x = self.act_fun(self.fc2(x))
        return self.fc3(x)
