"""
Wraps a trained (or training) policy network behind the BaseController
interface so it can be dropped straight into run_comparison.py alongside
the baselines.
"""

import numpy as np
import torch

from controllers.base_controller import BaseController
from controllers.rl.models import QNetwork

ACTION_IDLE, ACTION_UP, ACTION_DOWN, ACTION_STOP = 0, 1, 2, 3
N_ACTIONS_PER_ELEVATOR = 4


def flatten_state(state: dict, n_elevators: int, n_floors: int) -> np.ndarray:
    """Turns the env's dict state into a flat vector for the network.
    Centralizing this here means train.py and agent.py can't drift apart
    on state representation."""
    parts = [
        np.array(state["elevator_positions"], dtype=np.float32) / max(n_floors - 1, 1),
        np.array(state["elevator_directions"], dtype=np.float32),
        np.array(state["elevator_loads"], dtype=np.float32),
        np.array(state["hall_calls_up"], dtype=np.float32),
        np.array(state["hall_calls_down"], dtype=np.float32),
        np.array(state["car_calls"], dtype=np.float32).flatten(),
    ]
    return np.concatenate(parts)


class RLAgentController(BaseController):
    """DQN-based controller. Each elevator's action is selected via a
    shared Q-network conditioned on the full state plus that elevator's
    index, so a single network scales to any n_elevators without
    retraining per-config."""

    def __init__(self, n_elevators, n_floors, config=None, checkpoint_path: str | None = None):
        super().__init__(n_elevators, n_floors, config)
        state_dim = self._infer_state_dim(n_elevators, n_floors) + 1  # +1 for elevator index
        self.q_net = QNetwork(state_dim, N_ACTIONS_PER_ELEVATOR)
        if checkpoint_path:
            self.q_net.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
        self.q_net.eval()
        self.epsilon = 0.0  # greedy at eval time; train.py sets this higher during training

    @staticmethod
    def _infer_state_dim(n_elevators, n_floors) -> int:
        return n_elevators * 3 + n_floors * 2 + n_elevators * n_floors

    def select_action(self, state: dict) -> list[int]:
        base_vec = flatten_state(state, self.n_elevators, self.n_floors)
        actions = []
        for i in range(self.n_elevators):
            if np.random.rand() < self.epsilon:
                actions.append(np.random.randint(N_ACTIONS_PER_ELEVATOR))
                continue
            vec = np.concatenate([base_vec, [i / max(self.n_elevators - 1, 1)]])
            with torch.no_grad():
                q_values = self.q_net(torch.from_numpy(vec).float().unsqueeze(0))
            actions.append(int(torch.argmax(q_values, dim=1).item()))
        return actions