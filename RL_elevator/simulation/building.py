"""
Building holds per-floor waiting passenger queues and derives hall-call
state from them. Kept deliberately thin — elevators and passengers own
most of the interesting state.
"""

from simulation.passenger import Passenger


class Building:

    def __init__(self, n_floors: int, ground_floor_index: int = 0):
        self.n_floors = n_floors
        self.ground_floor_index = ground_floor_index
        # separate up/down queues per floor since a passenger waiting to
        # go up vs. down at the same floor should trigger different hall calls
        self.waiting_up: dict[int, list[Passenger]] = {f: [] for f in range(n_floors)}
        self.waiting_down: dict[int, list[Passenger]] = {f: [] for f in range(n_floors)}

    def reset(self):
        self.waiting_up = {f: [] for f in range(self.n_floors)}
        self.waiting_down = {f: [] for f in range(self.n_floors)}

    def add_passenger(self, passenger: Passenger):
        if passenger.direction == 1:
            self.waiting_up[passenger.origin_floor].append(passenger)
        else:
            self.waiting_down[passenger.origin_floor].append(passenger)

    def hall_calls_up(self) -> list[bool]:
        return [len(self.waiting_up[f]) > 0 for f in range(self.n_floors)]

    def hall_calls_down(self) -> list[bool]:
        return [len(self.waiting_down[f]) > 0 for f in range(self.n_floors)]

    def pop_waiting(self, floor: int, direction: int, max_count: int) -> list[Passenger]:
        """Remove and return up to max_count waiting passengers at floor going `direction`."""
        queue = self.waiting_up[floor] if direction == 1 else self.waiting_down[floor]
        taken, remaining = queue[:max_count], queue[max_count:]
        if direction == 1:
            self.waiting_up[floor] = remaining
        else:
            self.waiting_down[floor] = remaining
        return taken

    def all_waiting(self) -> list[Passenger]:
        result = []
        for q in self.waiting_up.values():
            result.extend(q)
        for q in self.waiting_down.values():
            result.extend(q)
        return result