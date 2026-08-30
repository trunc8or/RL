"""
Physics/timing helpers shared by env.py. Movement model is simplified to
constant velocity (no explicit accel/decel phases) -- acceleration_mps2
in config is accepted but currently unused. This is the single place to
upgrade if you later want a true trapezoidal velocity profile; nothing
in env.py's control flow depends on *how* floors_per_tick is computed.
"""


def floors_per_second(config: dict) -> float:
    elevator_cfg = config["elevator"]
    building_cfg = config["building"]
    return elevator_cfg["max_speed_mps"] / building_cfg["floor_height_m"]


def door_cycle_seconds(config: dict) -> float:
    elevator_cfg = config["elevator"]
    return (elevator_cfg["door_open_time_s"]
            + elevator_cfg["dwell_time_s"]
            + elevator_cfg["door_close_time_s"])