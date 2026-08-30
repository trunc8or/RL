"""
Passenger data model and stochastic arrival generation, driven by the
traffic profile config (see experiment/traffic_profiles.yaml).
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Passenger:
    id: int
    origin_floor: int
    destination_floor: int
    arrival_time: float          # sim time when passenger appeared / pressed hall call
    board_time: Optional[float] = None
    exit_time: Optional[float] = None

    @property
    def direction(self) -> int:
        return 1 if self.destination_floor > self.origin_floor else -1

    def wait_time(self, current_time: float) -> float:
        end = self.board_time if self.board_time is not None else current_time
        return end - self.arrival_time

    def travel_time(self) -> Optional[float]:
        if self.board_time is None or self.exit_time is None:
            return None
        return self.exit_time - self.board_time


class PassengerGenerator:
    """
    Produces new Passenger arrivals each tick according to a traffic
    profile dict (loaded from traffic_profiles.yaml). Supports:
      - type: "constant"   -> flat rate_per_min
      - type: "piecewise"  -> rate interpolated between breakpoints
                               (time_frac in [0,1] of episode_length_s)
      - origin/destination_floor_bias: "uniform" or "ground_heavy"
    """

    def __init__(self, traffic_config: dict, n_floors: int, episode_length_s: float,
                 ground_floor_index: int = 0, rng: np.random.Generator | None = None):
        self.config = traffic_config
        self.n_floors = n_floors
        self.episode_length_s = episode_length_s
        self.ground_floor_index = ground_floor_index
        self.rng = rng or np.random.default_rng()
        self._next_id = 0

    def _current_rate_per_min(self, current_time: float) -> float:
        if self.config["type"] == "constant":
            return self.config["rate_per_min"]

        # piecewise: linear interpolation between breakpoints
        frac = min(current_time / self.episode_length_s, 1.0)
        breakpoints = self.config["breakpoints"]
        for i in range(len(breakpoints) - 1):
            a, b = breakpoints[i], breakpoints[i + 1]
            if a["time_frac"] <= frac <= b["time_frac"]:
                span = b["time_frac"] - a["time_frac"]
                t = 0.0 if span == 0 else (frac - a["time_frac"]) / span
                return a["rate_per_min"] + t * (b["rate_per_min"] - a["rate_per_min"])
        return breakpoints[-1]["rate_per_min"]

    def _sample_floor(self, bias: str, exclude: int | None = None) -> int:
        if bias == "ground_heavy":
            if self.rng.random() < 0.8:
                return self.ground_floor_index
            choices = [f for f in range(self.n_floors) if f != self.ground_floor_index]
            return int(self.rng.choice(choices))
        # uniform
        choices = [f for f in range(self.n_floors) if f != exclude]
        return int(self.rng.choice(choices))

    def generate(self, current_time: float, time_step_s: float) -> list[Passenger]:
        """Poisson-process arrivals for this tick."""
        rate_per_sec = self._current_rate_per_min(current_time) / 60.0
        expected_arrivals = rate_per_sec * time_step_s
        n_arrivals = self.rng.poisson(expected_arrivals)

        new_passengers = []
        for _ in range(n_arrivals):
            origin = self._sample_floor(self.config["origin_floor_bias"])
            destination = self._sample_floor(self.config["destination_floor_bias"], exclude=origin)
            if destination == origin:  # guard against uniform sampling collisions
                continue
            new_passengers.append(Passenger(
                id=self._next_id,
                origin_floor=origin,
                destination_floor=destination,
                arrival_time=current_time,
            ))
            self._next_id += 1
        return new_passengers