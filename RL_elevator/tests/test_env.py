"""
Tests for simulation/env.py. Uses small hand-built configs rather than
loading YAML files, so these tests don't depend on file paths / pyyaml.
"""

import pytest

from simulation.env import ElevatorEnv, ACTION_IDLE, ACTION_UP, ACTION_DOWN


def make_config(n_elevators=1, n_floors=5, episode_length_s=60, time_step_s=1.0,
                 arrival_rate=4.0):
    return {
        "building": {
            "n_floors": n_floors,
            "n_elevators": n_elevators,
            "floor_height_m": 3.5,
            "ground_floor_index": 0,
        },
        "elevator": {
            "capacity": 10,
            "max_speed_mps": 2.5,
            "acceleration_mps2": 1.0,
            "door_open_time_s": 2.0,
            "door_close_time_s": 2.0,
            "dwell_time_s": 1.5,
        },
        "simulation": {
            "episode_length_s": episode_length_s,
            "time_step_s": time_step_s,
            "random_seed": 42,
        },
        "traffic": {
            "type": "constant",
            "rate_per_min": arrival_rate,
            "origin_floor_bias": "uniform",
            "destination_floor_bias": "uniform",
        },
        "reward": {
            "wait_time_weight": -1.0,
            "travel_time_weight": -0.5,
            "idle_penalty": -0.01,
            "energy_weight": 0.0,
        },
    }


def test_reset_returns_correct_state_shape():
    config = make_config(n_elevators=2, n_floors=8)
    env = ElevatorEnv(config)
    state = env.reset(seed=1)

    assert len(state["elevator_positions"]) == 2
    assert len(state["elevator_directions"]) == 2
    assert len(state["elevator_loads"]) == 2
    assert len(state["hall_calls_up"]) == 8
    assert len(state["hall_calls_down"]) == 8
    assert len(state["car_calls"]) == 2
    assert all(len(calls) == 8 for calls in state["car_calls"])


def test_reset_starts_elevators_at_ground_floor():
    config = make_config(n_elevators=3, n_floors=10)
    env = ElevatorEnv(config)
    state = env.reset(seed=1)
    assert state["elevator_positions"] == [0, 0, 0]


def test_step_advances_time_by_time_step():
    config = make_config(time_step_s=1.0, episode_length_s=60)
    env = ElevatorEnv(config)
    env.reset(seed=1)
    _, _, _, info = env.step([ACTION_IDLE])
    assert info["time"] == pytest.approx(1.0)


def test_episode_terminates_at_episode_length():
    config = make_config(episode_length_s=5, time_step_s=1.0)
    env = ElevatorEnv(config)
    env.reset(seed=1)
    done = False
    steps = 0
    while not done:
        _, _, done, _ = env.step([ACTION_IDLE])
        steps += 1
        assert steps <= 10, "Episode should have terminated by now"
    assert steps == 5


def test_elevator_moves_up_when_commanded():
    config = make_config(n_floors=5)
    env = ElevatorEnv(config)
    state = env.reset(seed=1)
    start_floor = state["elevator_positions"][0]

    for _ in range(20):  # enough ticks to guarantee at least one floor transition
        state, _, done, _ = env.step([ACTION_UP])
        if done:
            break

    assert state["elevator_positions"][0] > start_floor


def test_elevator_never_exceeds_floor_bounds():
    """Regression test: elevators must not overshoot the top or bottom
    floor even when commanded to keep moving in one direction."""
    config = make_config(n_floors=5, episode_length_s=120)
    env = ElevatorEnv(config)
    state = env.reset(seed=1)

    done = False
    while not done:
        state, _, done, _ = env.step([ACTION_UP])
        assert 0 <= state["elevator_positions"][0] <= 4


def test_elevator_never_goes_below_zero():
    config = make_config(n_floors=5, episode_length_s=120)
    env = ElevatorEnv(config)
    state = env.reset(seed=1)

    done = False
    while not done:
        state, _, done, _ = env.step([ACTION_DOWN])
        assert 0 <= state["elevator_positions"][0] <= 4


def test_step_rejects_wrong_number_of_actions():
    config = make_config(n_elevators=2)
    env = ElevatorEnv(config)
    env.reset(seed=1)
    with pytest.raises(AssertionError):
        env.step([ACTION_IDLE])  # only 1 action for 2 elevators


def test_same_seed_produces_same_passenger_arrivals():
    config = make_config(episode_length_s=30)
    env_a = ElevatorEnv(config)
    env_b = ElevatorEnv(config)
    env_a.reset(seed=7)
    env_b.reset(seed=7)

    for _ in range(30):
        state_a, _, done_a, _ = env_a.step([ACTION_IDLE])
        state_b, _, done_b, _ = env_b.step([ACTION_IDLE])
        assert state_a["hall_calls_up"] == state_b["hall_calls_up"]
        assert state_a["hall_calls_down"] == state_b["hall_calls_down"]
        if done_a:
            break