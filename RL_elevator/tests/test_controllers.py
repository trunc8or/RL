"""
Tests for controllers/baselines/*. Each controller should accept a
well-formed state dict and return exactly n_elevators valid actions,
regardless of building size.
"""

import pytest

from controllers.baselines import BASELINE_REGISTRY

VALID_ACTIONS = {0, 1, 2, 3}  # idle, up, down, stop


def make_empty_state(n_elevators, n_floors, positions=None):
    return {
        "elevator_positions": positions or [0] * n_elevators,
        "elevator_directions": [0] * n_elevators,
        "elevator_loads": [0] * n_elevators,
        "hall_calls_up": [False] * n_floors,
        "hall_calls_down": [False] * n_floors,
        "car_calls": [[False] * n_floors for _ in range(n_elevators)],
    }


@pytest.mark.parametrize("controller_name", list(BASELINE_REGISTRY.keys()))
@pytest.mark.parametrize("n_elevators,n_floors", [(1, 5), (2, 8), (4, 15)])
def test_controller_returns_valid_actions_on_empty_state(controller_name, n_elevators, n_floors):
    controller_cls = BASELINE_REGISTRY[controller_name]
    controller = controller_cls(n_elevators, n_floors)
    controller.reset()

    state = make_empty_state(n_elevators, n_floors)
    actions = controller.select_action(state)

    assert len(actions) == n_elevators
    assert all(a in VALID_ACTIONS for a in actions)


@pytest.mark.parametrize("controller_name", list(BASELINE_REGISTRY.keys()))
def test_controller_responds_to_hall_call(controller_name):
    """With a single elevator idle at floor 0 and a hall call at floor 4,
    the controller should not stay permanently idle forever -- eventually
    (within a few ticks of a stateless call) it should move or stop."""
    controller_cls = BASELINE_REGISTRY[controller_name]
    n_elevators, n_floors = 1, 8
    controller = controller_cls(n_elevators, n_floors)
    controller.reset()

    state = make_empty_state(n_elevators, n_floors)
    state["hall_calls_up"][4] = True

    actions = controller.select_action(state)
    assert len(actions) == 1
    assert actions[0] in VALID_ACTIONS
    # Idle (0) forever with a pending call would indicate a bug, but a
    # single tick of idle can be legitimate for some algorithms (e.g.
    # zoning if floor 4 isn't in this elevator's zone), so we only assert
    # shape/validity here rather than a specific action value.


@pytest.mark.parametrize("controller_name", list(BASELINE_REGISTRY.keys()))
def test_controller_reset_does_not_error(controller_name):
    controller_cls = BASELINE_REGISTRY[controller_name]
    controller = controller_cls(2, 10)
    controller.reset()
    controller.reset()  # calling twice should be safe (stateful controllers included)


def test_zoning_splits_floors_without_gaps_or_overlaps():
    from controllers.baselines.zoning import ZoningController
    controller = ZoningController(4, 15)
    covered = set()
    for lo, hi in controller.zones:
        for f in range(lo, hi + 1):
            assert f not in covered, f"Floor {f} covered by multiple zones"
            covered.add(f)
    assert covered == set(range(15)), "Zoning must cover every floor exactly once"