"""
First-come-first-served: calls are serviced strictly in the order they
arrived, regardless of elevator position. Deliberately naive — useful as
a worst-case-ish lower bound in comparisons.
"""

from collections import deque
from controllers.base_controller import BaseController

ACTION_IDLE, ACTION_UP, ACTION_DOWN, ACTION_STOP = 0, 1, 2, 3


class FCFSController(BaseController):

    def __init__(self, n_elevators, n_floors, config=None):
        super().__init__(n_elevators, n_floors, config)
        self._queue = deque()
        self._seen = set()

    def reset(self):
        self._queue.clear()
        self._seen.clear()

    def select_action(self, state: dict) -> list[int]:
        hall_up = state["hall_calls_up"]
        hall_down = state["hall_calls_down"]
        positions = state["elevator_positions"]

        for floor, up in enumerate(hall_up):
            if up and ("up", floor) not in self._seen:
                self._queue.append(("up", floor))
                self._seen.add(("up", floor))
        for floor, down in enumerate(hall_down):
            if down and ("down", floor) not in self._seen:
                self._queue.append(("down", floor))
                self._seen.add(("down", floor))

        actions = [ACTION_IDLE] * self.n_elevators
        assigned = set()

        # Assign the oldest unhandled call to the first free elevator.
        for i in range(self.n_elevators):
            if not self._queue:
                break
            _, target_floor = self._queue[0]
            if positions[i] in assigned:
                continue
            if positions[i] == target_floor:
                actions[i] = ACTION_STOP
                self._queue.popleft()
                self._seen.discard(("up", target_floor))
                self._seen.discard(("down", target_floor))
            else:
                actions[i] = ACTION_UP if target_floor > positions[i] else ACTION_DOWN
            assigned.add(positions[i])

        return actions