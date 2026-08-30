"""
Static zoning: building is divided into fixed floor bands, one per
elevator. Each elevator only services calls within its zone. Classic
approach for very predictable traffic (e.g. residential).
"""

from controllers.base_controller import BaseController

ACTION_IDLE, ACTION_UP, ACTION_DOWN, ACTION_STOP = 0, 1, 2, 3


class ZoningController(BaseController):

    def __init__(self, n_elevators, n_floors, config=None):
        super().__init__(n_elevators, n_floors, config)
        self.zones = self._build_zones()

    def _build_zones(self) -> list[tuple[int, int]]:
        """Split floors into n_elevators contiguous, roughly equal bands."""
        floors_per_zone = self.n_floors / self.n_elevators
        zones = []
        for i in range(self.n_elevators):
            lo = round(i * floors_per_zone)
            hi = round((i + 1) * floors_per_zone) - 1
            zones.append((lo, max(lo, hi)))
        return zones

    def select_action(self, state: dict) -> list[int]:
        positions = state["elevator_positions"]
        car_calls = state["car_calls"]
        hall_up = state["hall_calls_up"]
        hall_down = state["hall_calls_down"]

        actions = []
        for i, (lo, hi) in enumerate(self.zones):
            pos = positions[i]
            targets = {f for f, pressed in enumerate(car_calls[i]) if pressed}
            targets |= {f for f in range(lo, hi + 1) if hall_up[f] or hall_down[f]}

            if not targets:
                actions.append(ACTION_IDLE)
            elif pos in targets:
                actions.append(ACTION_STOP)
            else:
                closest = min(targets, key=lambda f: abs(f - pos))
                actions.append(ACTION_UP if closest > pos else ACTION_DOWN)
        return actions