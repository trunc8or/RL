"""
Classic "collective control": each elevator continues in its current
direction, picking up all calls along the way, until no more calls exist
ahead of it in that direction — then it reverses. This is the algorithm
that shipped in most elevators for decades before computerized dispatch.
"""

from controllers.base_controller import BaseController

ACTION_IDLE, ACTION_UP, ACTION_DOWN, ACTION_STOP = 0, 1, 2, 3


class CollectiveControlController(BaseController):

    def __init__(self, n_elevators, n_floors, config=None):
        super().__init__(n_elevators, n_floors, config)
        self._directions = [1] * n_elevators  # start heading up by default

    def reset(self):
        self._directions = [1] * self.n_elevators

    def _calls_ahead(self, pos, direction, car_calls_i, hall_up, hall_down) -> bool:
        floor_range = range(pos + 1, self.n_floors) if direction == 1 else range(pos - 1, -1, -1)
        for f in floor_range:
            if car_calls_i[f]:
                return True
            if direction == 1 and hall_up[f]:
                return True
            if direction == -1 and hall_down[f]:
                return True
        return False

    def select_action(self, state: dict) -> list[int]:
        positions = state["elevator_positions"]
        car_calls = state["car_calls"]
        hall_up = state["hall_calls_up"]
        hall_down = state["hall_calls_down"]

        actions = []
        for i, pos in enumerate(positions):
            direction = self._directions[i]

            # Stop if there's a call at this exact floor, in any relevant direction.
            if car_calls[i][pos] or hall_up[pos] or hall_down[pos]:
                actions.append(ACTION_STOP)
                continue

            if not self._calls_ahead(pos, direction, car_calls[i], hall_up, hall_down):
                direction *= -1
                self._directions[i] = direction
                if not self._calls_ahead(pos, direction, car_calls[i], hall_up, hall_down):
                    actions.append(ACTION_IDLE)
                    continue

            actions.append(ACTION_UP if direction == 1 else ACTION_DOWN)
        return actions