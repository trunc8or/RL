"""
Abstract interface that every controller (baseline or RL) must implement.
This is what makes run_comparison.py able to swap controllers freely.
"""

from abc import ABC, abstractmethod


class BaseController(ABC):
    """
    A controller receives the full building state each timestep and
    returns per-elevator actions. Keeping this interface uniform is what
    lets baselines and RL agents be benchmarked apples-to-apples.
    """

    def __init__(self, n_elevators: int, n_floors: int, config: dict | None = None):
        self.n_elevators = n_elevators
        self.n_floors = n_floors
        self.config = config or {}

    @abstractmethod
    def select_action(self, state: dict) -> list[int]:
        """
        Args:
            state: dict produced by env, expected to contain at least:
                - 'elevator_positions': list[int], current floor per elevator
                - 'elevator_directions': list[int], -1/0/1 per elevator
                - 'elevator_loads': list[int], current passenger count per elevator
                - 'hall_calls_up': list[bool], length n_floors
                - 'hall_calls_down': list[bool], length n_floors
                - 'car_calls': list[list[bool]], per-elevator internal button presses

        Returns:
            actions: list[int], one per elevator. Convention (adjust to taste):
                0 = idle/hold, 1 = move up, 2 = move down,
                3 = open doors / stop at this floor
        """
        raise NotImplementedError

    def reset(self):
        """Optional hook for controllers with internal state (e.g. RL agent's hidden state)."""
        pass

    def name(self) -> str:
        return self.__class__.__name__