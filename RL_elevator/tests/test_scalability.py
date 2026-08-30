"""
Confirms the environment and every baseline controller run without error
across the full target range: from the smallest debug config (1x5) up to
the full benchmark scale (4x15), with no hardcoded assumptions breaking.
"""

import pytest

from controllers.baselines import BASELINE_REGISTRY
from simulation.env import ElevatorEnv
from simulation.metrics import compute_episode_metrics


def make_config(n_elevators, n_floors, episode_length_s=120):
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
            "time_step_s": 1.0,
            "random_seed": 42,
        },
        "traffic": {
            "type": "constant",
            "rate_per_min": 6.0,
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


SCALE_CONFIGS = [
    (1, 5),   # smallest debug scale
    (2, 8),   # mid-size
    (4, 15),  # full target benchmark scale
]


@pytest.mark.parametrize("n_elevators,n_floors", SCALE_CONFIGS)
@pytest.mark.parametrize("controller_name", list(BASELINE_REGISTRY.keys()))
def test_full_episode_runs_at_scale(controller_name, n_elevators, n_floors):
    config = make_config(n_elevators, n_floors)
    env = ElevatorEnv(config)
    controller_cls = BASELINE_REGISTRY[controller_name]
    controller = controller_cls(n_elevators, n_floors, config=config)

    state = env.reset(seed=1)
    controller.reset()

    episode_log = []
    done = False
    step_count = 0
    max_steps = config["simulation"]["episode_length_s"] + 5  # safety margin

    while not done:
        actions = controller.select_action(state)
        state, reward, done, info = env.step(actions)
        episode_log.append(info)
        step_count += 1
        assert step_count <= max_steps, f"{controller_name} at {n_elevators}x{n_floors} never terminated"

    metrics = compute_episode_metrics(episode_log)
    # Sanity bounds, not strict correctness -- this test is about "doesn't
    # crash and produces plausible numbers", not "is optimal"
    assert metrics["avg_wait_time_s"] >= 0
    assert metrics["throughput_per_hour"] >= 0


def test_larger_building_does_not_crash_with_more_elevators_than_floors_would_allow():
    """Edge case: fewer floors than elevators should still be handled
    gracefully (unusual but not invalid config)."""
    config = make_config(n_elevators=4, n_floors=3)
    env = ElevatorEnv(config)
    state = env.reset(seed=1)
    assert len(state["elevator_positions"]) == 4


def test_single_floor_building_is_handled_or_rejected_explicitly():
    """A 1-floor building is degenerate (no possible travel). Document
    actual current behavior rather than assuming -- update this test once
    a decision is made on whether to reject such configs upstream."""
    config = make_config(n_elevators=1, n_floors=1)
    env = ElevatorEnv(config)
    state = env.reset(seed=1)
    assert state["elevator_positions"] == [0]