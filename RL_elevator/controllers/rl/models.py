"""
Network architectures for the RL agent. Both DQN and PPO variants defined
here so train.py can switch algorithms via config without touching env code.
"""

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """Simple feedforward Q-network for DQN. state_dim/action_dim are
    computed dynamically from env spaces so this scales from 1x5 to 4x15
    without code changes."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ActorCritic(nn.Module):
    """Shared-trunk actor-critic for PPO. Outputs per-elevator action
    logits (treating multi-elevator control as a factored/multi-discrete
    action space) plus a scalar state value."""

    def __init__(self, state_dim: int, n_elevators: int, n_actions_per_elevator: int,
                 hidden_dim: int = 256):
        super().__init__()
        self.n_elevators = n_elevators
        self.n_actions_per_elevator = n_actions_per_elevator

        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.actor_head = nn.Linear(hidden_dim, n_elevators * n_actions_per_elevator)
        self.critic_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor):
        features = self.trunk(x)
        logits = self.actor_head(features).view(-1, self.n_elevators, self.n_actions_per_elevator)
        value = self.critic_head(features).squeeze(-1)
        return logits, value