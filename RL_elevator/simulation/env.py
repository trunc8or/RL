"""
Gym-style elevator environment. State/action space are built dynamically
from config['building']['n_elevators'] / ['n_floors'], so the same class
runs config/small.yaml (1x5) and config/large.yaml (4x15) unchanged.

Action encoding per elevator (matches controllers/base_controller.py):
    0 = idle/hold
    1 = move up
    2 = move down
    3 = open doors / stop at this floor
"""

import numpy as np

from simulation.building import Building
from simulation.dynamics import floors_per_second, door_cycle_seconds
from simulation.elevator import Elevator, IDLE, MOVING_UP, MOVING_DOWN, DOORS_OPEN
from simulation.passenger import PassengerGenerator

ACTION_IDLE, ACTION_UP, ACTION_DOWN, ACTION_STOP = 0, 1, 2, 3


class ElevatorEnv:

    def __init__(self, config: dict):
        self.config = config
        self.building_cfg = config["building"]
        self.sim_cfg = config["simulation"]
        self.reward_cfg = config["reward"]

        self.n_floors = self.building_cfg["n_floors"]
        self.n_elevators = self.building_cfg["n_elevators"]
        self.ground_floor_index = self.building_cfg.get("ground_floor_index", 0)

        self.time_step_s = self.sim_cfg["time_step_s"]
        self.episode_length_s = self.sim_cfg["episode_length_s"]

        self.floors_per_tick = floors_per_second(config) * self.time_step_s
        self.door_cycle_s = door_cycle_seconds(config)

        self.building: Building | None = None
        self.elevators: list[Elevator] = []
        self.passenger_gen: PassengerGenerator | None = None
        self.current_time = 0.0
        self.rng = np.random.default_rng()

    # ------------------------------------------------------------------
    # Core Gym-style API
    # ------------------------------------------------------------------

    def reset(self, seed: int | None = None) -> dict:
        seed = seed if seed is not None else self.sim_cfg.get("random_seed", 0)
        self.rng = np.random.default_rng(seed)

        self.building = Building(self.n_floors, self.ground_floor_index)
        self.elevators = [
            Elevator(i, self.building_cfg["elevator_capacity"]
                        if "elevator_capacity" in self.building_cfg
                        else self.config["elevator"]["capacity"],
                     self.n_floors, start_floor=self.ground_floor_index)
            for i in range(self.n_elevators)
        ]
        self.passenger_gen = PassengerGenerator(
            traffic_config=self.config["traffic"],
            n_floors=self.n_floors,
            episode_length_s=self.episode_length_s,
            ground_floor_index=self.ground_floor_index,
            rng=self.rng,
        )
        self.current_time = 0.0
        return self._get_state()

    def step(self, actions: list[int]):
        assert len(actions) == self.n_elevators, \
            f"Expected {self.n_elevators} actions, got {len(actions)}"

        boarded_wait_times = []
        exited_travel_times = []
        stops_this_tick = 0

        # 1. Spawn new passengers for this tick
        new_passengers = self.passenger_gen.generate(self.current_time, self.time_step_s)
        for p in new_passengers:
            self.building.add_passenger(p)

        # 2. Advance each elevator according to its action + current state
        for elevator, action in zip(self.elevators, actions):
            stops_this_tick += self._step_elevator(
                elevator, action, boarded_wait_times, exited_travel_times
            )

        self.current_time += self.time_step_s
        done = self.current_time >= self.episode_length_s

        reward = self._compute_reward(boarded_wait_times, exited_travel_times, stops_this_tick)

        info = {
            "time": self.current_time,
            "boarded_wait_times": boarded_wait_times,
            "exited_travel_times": exited_travel_times,
            "stops": stops_this_tick,
        }
        return self._get_state(), reward, done, info

    # ------------------------------------------------------------------
    # Internal mechanics
    # ------------------------------------------------------------------

    def _step_elevator(self, elevator: Elevator, action: int,
                        boarded_wait_times: list, exited_travel_times: list) -> int:
        """Returns 1 if this elevator opened its doors (stopped) this tick, else 0."""

        if elevator.state == DOORS_OPEN:
            elevator.door_timer -= self.time_step_s
            if elevator.door_timer <= 0:
                elevator.state = IDLE
            return 1  # still counted as "stopped" while doors are open

        if elevator.state in (MOVING_UP, MOVING_DOWN):
            # Elevator mid-flight: physically can't accept a new action or
            # reverse direction until it reaches the next floor. This
            # models real elevator behavior and simplifies the action space
            # meaningfully -- actions issued while moving are ignored.
            step = self.floors_per_tick if elevator.state == MOVING_UP else -self.floors_per_tick
            elevator.position += step
            reached_floor = (elevator.state == MOVING_UP and
                              elevator.position >= elevator.current_floor()) or \
                             (elevator.state == MOVING_DOWN and
                              elevator.position <= elevator.current_floor())
            # snap to floor once we've traveled the full floor_per_tick distance
            floor_target = round(elevator.position)
            if abs(elevator.position - floor_target) < self.floors_per_tick:
                elevator.position = float(floor_target)
                has_call_here = (
                    floor_target in elevator.car_calls
                    or (elevator.state == MOVING_UP and self.building.waiting_up[floor_target])
                    or (elevator.state == MOVING_DOWN and self.building.waiting_down[floor_target])
                )
                at_boundary = (
                    (elevator.state == MOVING_UP and floor_target >= self.n_floors - 1)
                    or (elevator.state == MOVING_DOWN and floor_target <= 0)
                )
                if has_call_here:
                    return self._open_doors(elevator, boarded_wait_times, exited_travel_times)
                elif at_boundary:
                    elevator.state = IDLE
            return 0

        # elevator.state == IDLE: accept the requested action
        if action == ACTION_STOP:
            return self._open_doors(elevator, boarded_wait_times, exited_travel_times)
        elif action == ACTION_UP and elevator.current_floor() < self.n_floors - 1:
            elevator.state = MOVING_UP
        elif action == ACTION_DOWN and elevator.current_floor() > 0:
            elevator.state = MOVING_DOWN
        # ACTION_IDLE, or an UP/DOWN request at a building boundary: stay idle
        return 0

    def _open_doors(self, elevator: Elevator, boarded_wait_times: list,
                     exited_travel_times: list) -> int:
        elevator.state = DOORS_OPEN
        elevator.door_timer = self.door_cycle_s
        floor = elevator.current_floor()

        # Alight first, then board, matching real elevator boarding order
        exiting = elevator.alight_at_current_floor(self.current_time)
        exited_travel_times.extend(p.travel_time() for p in exiting)

        free_capacity = elevator.capacity - elevator.load()
        if free_capacity > 0:
            # Board in the direction the elevator will continue -- simplified
            # here to "whichever queue is non-empty", since direction intent
            # isn't tracked once idle. Upgrade: infer from car_calls if any.
            direction = 1 if self.building.waiting_up[floor] else -1
            boarding = self.building.pop_waiting(floor, direction, free_capacity)
            for p in boarding:
                elevator.board(p, self.current_time)
                boarded_wait_times.append(p.wait_time(self.current_time))

        return 1

    def _compute_reward(self, boarded_wait_times, exited_travel_times, stops_this_tick) -> float:
        # Penalize ongoing wait for everyone still waiting (not just those who boarded)
        still_waiting = self.building.all_waiting()
        wait_penalty = sum(p.wait_time(self.current_time) for p in still_waiting) \
            * self.reward_cfg["wait_time_weight"] / max(len(still_waiting), 1)

        travel_penalty = (sum(t for t in exited_travel_times) *
                           self.reward_cfg["travel_time_weight"] / max(len(exited_travel_times), 1)
                           if exited_travel_times else 0.0)

        idle_penalty = 0.0
        for elevator in self.elevators:
            has_pending_call = bool(elevator.car_calls) or any(
                self.building.hall_calls_up()) or any(self.building.hall_calls_down())
            if elevator.state == IDLE and has_pending_call:
                idle_penalty += self.reward_cfg["idle_penalty"]

        return wait_penalty + travel_penalty + idle_penalty

    def _get_state(self) -> dict:
        return {
            "elevator_positions": [e.current_floor() for e in self.elevators],
            "elevator_directions": [e.direction() for e in self.elevators],
            "elevator_loads": [e.load() for e in self.elevators],
            "hall_calls_up": self.building.hall_calls_up(),
            "hall_calls_down": self.building.hall_calls_down(),
            "car_calls": [
                [f in e.car_calls for f in range(self.n_floors)]
                for e in self.elevators
            ],
        }