"""
Unit tests for simulation/dynamics.py -- pure functions, no env needed.
"""

from simulation.dynamics import floors_per_second, door_cycle_seconds


def make_config(max_speed_mps=2.5, floor_height_m=3.5,
                 door_open_time_s=2.0, dwell_time_s=1.5, door_close_time_s=2.0):
    return {
        "elevator": {
            "max_speed_mps": max_speed_mps,
            "door_open_time_s": door_open_time_s,
            "dwell_time_s": dwell_time_s,
            "door_close_time_s": door_close_time_s,
        },
        "building": {"floor_height_m": floor_height_m},
    }


def test_floors_per_second_basic():
    config = make_config(max_speed_mps=2.5, floor_height_m=3.5)
    result = floors_per_second(config)
    assert abs(result - (2.5 / 3.5)) < 1e-9


def test_floors_per_second_scales_with_speed():
    slow = floors_per_second(make_config(max_speed_mps=1.0))
    fast = floors_per_second(make_config(max_speed_mps=5.0))
    assert fast > slow


def test_door_cycle_seconds_sums_components():
    config = make_config(door_open_time_s=2.0, dwell_time_s=1.5, door_close_time_s=2.0)
    assert door_cycle_seconds(config) == 5.5