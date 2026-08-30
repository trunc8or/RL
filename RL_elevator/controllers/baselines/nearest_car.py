"""
Nearest-car (a.k.a. "closest elevator") dispatch — the most common
real-world default. For each hall call, assign the elevator with the
smallest travel distance that is idle or already moving toward it.
"""

from controllers.base_controller import BaseController

ACTION_IDLE, ACTION_UP, ACTION_DOWN, ACTION_STOP = 0, 1, 2, 3


class NearestCarController(BaseController):

    def select_action(self, state: dict) -> list[int]:
        positions = state["elevator_positions"]
        directions = state["elevator_directions"]
        car_calls = state["car_calls"]
        hall_up = state["hall_calls_up"]
        hall_down = state["hall_calls_down"]

        # Build the set of "assigned" target floors for each elevator: any
        # car call plus any hall call this elevator has claimed this tick.
        targets = [set(f for f, pressed in enumerate(calls) if pressed)
                   for calls in car_calls]

        pending_hall_floors = [f for f, up in enumerate(hall_up) if up]
        pending_hall_floors += [f for f, down in enumerate(hall_down) if down]

        for floor in pending_hall_floors:
            best_idx, best_dist = None, float("inf")
            for i, pos in enumerate(positions):
                dist = abs(pos - floor)
                # Prefer elevators already heading toward the call
                if directions[i] != 0:
                    heading_toward = (directions[i] == 1 and floor >= pos) or \
                                      (directions[i] == -1 and floor <= pos)
                    if not heading_toward:
                        dist += self.n_floors  # penalize wrong-direction cars
                if dist < best_dist:
                    best_dist, best_idx = dist, i
            if best_idx is not None:
                targets[best_idx].add(floor)

        actions = []
        for i, pos in enumerate(positions):
            if not targets[i]:
                actions.append(ACTION_IDLE)
                continue
            if pos in targets[i]:
                actions.append(ACTION_STOP)
            else:
                closest_target = min(targets[i], key=lambda f: abs(f - pos))
                actions.append(ACTION_UP if closest_target > pos else ACTION_DOWN)
        return actions