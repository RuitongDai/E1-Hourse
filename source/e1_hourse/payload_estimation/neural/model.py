"""Supervised mass regression. Input is a full window, no implicit recurrent state."""

import torch
from torch import nn

from deploy.common.estimation.features import WIDTH


class GRUEstimator(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.encoder = nn.Sequential(nn.Linear(WIDTH, 64), nn.ELU())
        self.gru = nn.GRU(64, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.ELU(), nn.Linear(64, 1), nn.Sigmoid())

    def forward(self, x):
        seq = self.encoder(((x - self.mean) * self.scale).clamp(-8.0, 8.0))
        _, hidden = self.gru(seq)
        return self.head(hidden[-1])
