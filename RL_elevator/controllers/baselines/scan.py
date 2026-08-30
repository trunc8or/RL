"""
SCAN / LOOK algorithm, borrowed from disk-scheduling. Very similar in
spirit to collective control, but explicitly sweeps floor 0 -> top ->
floor 0 servicing everything in the current sweep direction, rather than
reversing as soon as no calls remain ahead (it only reverses at the
building's physical ends, "elevator algorithm" style) — good baseline
for comparing sweep-based vs. on-demand-reversal strategies.
"""

from controllers.base_controller import BaseController

ACTION_IDLE, ACTION_UP, ACTION_DOWN, ACTION_STOP = 0, 1, 2, 3


class ScanController(BaseController):

    def __init__(self, n_elevators, n_floors, config=None):
        super().__init__(n_elevators, n_floors, config)
        self._directions = [1] * n_elevators

    def reset(self):
        self._directions = [1] * self.n_elevators

    def select_action(self, state: dict) -> list[int]:
        positions = state["elevator_positions"]
        car_calls = state["car_calls"]
        hall_up = state["hall_calls_up"]
        hall_down = state["hall_calls_down"]

        actions = []
        for i, pos in enumerate(positions):
            direction = self._directions[i]

            if car_calls[i][pos] or hall_up[pos] or hall_down[pos]:
                actions.append(ACTION_STOP)
                continue

            # Reverse only at physical building ends (true SCAN behavior)
            if pos >= self.n_floors - 1:
                direction = -1
            elif pos <= 0:
                direction = 1
            self._directions[i] = direction

            actions.append(ACTION_UP if direction == 1 else ACTION_DOWN)
        return actions