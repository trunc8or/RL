"""
Elevator state machine: idle / moving / doors_open. Movement uses a
simplified constant-velocity model (see dynamics.py) rather than full
accel/decel kinematics -- accurate enough for RL training signal and
baseline comparison, and easy to upgrade later without touching env.py's
control flow.
"""

from simulation.passenger import Passenger

IDLE, MOVING_UP, MOVING_DOWN, DOORS_OPEN = 0, 1, 2, 3


class Elevator:

    def __init__(self, elevator_id: int, capacity: int, n_floors: int,
                 start_floor: int = 0):
        self.id = elevator_id
        self.capacity = capacity
        self.n_floors = n_floors

        self.position = float(start_floor)   # continuous; current_floor() rounds this
        self.state = IDLE
        self.door_timer = 0.0                # seconds remaining in current door cycle
        self.passengers: list[Passenger] = []
        self.car_calls: set[int] = set()     # floors requested from inside the car

    def reset(self, start_floor: int = 0):
        self.position = float(start_floor)
        self.state = IDLE
        self.door_timer = 0.0
        self.passengers = []
        self.car_calls = set()

    def current_floor(self) -> int:
        return int(round(self.position))

    def is_full(self) -> bool:
        return len(self.passengers) >= self.capacity

    def direction(self) -> int:
        if self.state == MOVING_UP:
            return 1
        if self.state == MOVING_DOWN:
            return -1
        return 0

    def request_floor(self, floor: int):
        self.car_calls.add(floor)

    def load(self) -> int:
        return len(self.passengers)

    def board(self, passenger: Passenger, current_time: float):
        passenger.board_time = current_time
        self.passengers.append(passenger)
        self.car_calls.add(passenger.destination_floor)

    def alight_at_current_floor(self, current_time: float) -> list[Passenger]:
        floor = self.current_floor()
        exiting = [p for p in self.passengers if p.destination_floor == floor]
        for p in exiting:
            p.exit_time = current_time
        self.passengers = [p for p in self.passengers if p.destination_floor != floor]
        self.car_calls.discard(floor)
        return exiting