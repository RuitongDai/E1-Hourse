"""Frozen, batched E1 position policy. Never registered with the PPO optimizer."""

import hashlib
from pathlib import Path

import torch

from isaaclab.utils import index_fill_


class FrozenNominalPolicy:
    def __init__(self, path, num_envs, device):
        path = Path(path)
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.actor = torch.jit.load(str(path), map_location=device).eval()
        for param in self.actor.parameters():
            param.requires_grad_(False)
        self.current = torch.zeros(num_envs, 26, device=device)
        self.previous = torch.zeros_like(self.current)
        self.observation = None

    @torch.no_grad()
    def compute(self, observation):
        if observation.shape != (self.current.shape[0], 89):
            raise ValueError(f"Expected [N, 89] nominal input, got {observation.shape}")
        action = self.actor(observation)
        if action.shape != self.current.shape:
            raise ValueError(f"Expected [N, 26] nominal output, got {action.shape}")
        self.current.copy_(action)
        self.observation = observation

    def advance(self):
        # Only executing an action advances history, never a repeated observation read.
        self.previous.copy_(self.current)
        self.observation = None

    def reset(self, env_ids=None):
        index_fill_(self.current, env_ids, 0.0)
        index_fill_(self.previous, env_ids, 0.0)
        self.observation = None
