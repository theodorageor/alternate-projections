"""PyTorch port of src/models/fc.py (projected-bayes).

FC_NN: input -> [Linear -> tanh] x num_layers -> Linear(out_dims).
Weights use Flax's default Dense initialisation (LeCun normal: truncated
normal with variance 1/fan_in) and biases start at zero, so the starting
distribution matches the JAX model. The values themselves differ, because
JAX and PyTorch use different random number generators.
"""
import math

import torch
from torch import nn

# Flax's truncated normal is cut at +-2 std and rescaled so the variance stays 1/fan_in.
_TRUNC_STD_CORRECTION = 0.87962566103423978


def lecun_normal_(weight: torch.Tensor) -> None:
    fan_in = weight.shape[1]
    std = math.sqrt(1.0 / fan_in) / _TRUNC_STD_CORRECTION
    nn.init.trunc_normal_(weight, mean=0.0, std=std, a=-2 * std, b=2 * std)


class FC_NN(nn.Module):
    def __init__(self, in_dims: int = 1, out_dims: int = 1,
                 hidden_dim: int = 64, num_layers: int = 3):
        super().__init__()
        layers, d = [], in_dims
        for _ in range(num_layers):
            layers += [nn.Linear(d, hidden_dim), nn.Tanh()]
            d = hidden_dim
        layers.append(nn.Linear(d, out_dims))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                lecun_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = x.reshape(x.shape[0], -1)
        return self.net(x)
