"""PyTorch MLP challenger for the cancellation task (Part B, Stage 3)."""
import torch
from torch import nn


class CancelMLP(nn.Module):
    """in -> Linear(64) -> BN -> ReLU -> Linear(32) -> BN -> ReLU -> Linear(1) (logit; no BN / ReLU on output)."""

    def __init__(self, n_in):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(n_in, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        self.act = nn.ReLU()
        for lin in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")  # He initialisation
            nn.init.zeros_(lin.bias)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(-1)


def param_count_formula(n_in):
    linear = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1)
    batchnorm = 2 * 64 + 2 * 32  # scale (gamma) and shift (beta)
    return linear + batchnorm, linear, batchnorm
