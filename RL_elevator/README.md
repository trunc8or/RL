# Elevator RL

Reinforcement-learning elevator dispatch, benchmarked against classic
baseline algorithms (nearest-car, FCFS, zoning, collective control, SCAN).
Scales from a 1-elevator/5-floor debug config up to the target 4-elevator/
15-floor benchmark without any code changes.

## Setup

```bash
pip install -r requirements.txt
```

## Project layout
RL_elevator/
    config/ # building/elevator/traffic/reward parameters (YAML)
    simulation/ # core simulation: Building, Elevator, Passenger, ElevatorEnv
    controllers/ # dispatch policies -- baselines and RL agent
        baselines/ # nearest_car, fcfs, zoning, collective_control, scan
        rl/ # DQN agent, training loop, network + replay buffer
    experiment/ # entrypoints: run_baseline, run_training, run_comparison
    analysis/ # aggregate run logs into comparison tables + plots
    tests/ # pytest suite
    results/ # logs / checkpoints / plots (generated, not checked in)


## Quick start

Run a single baseline controller:
```bash
python -m experiment.run_baseline --controller nearest_car --config config/small.yaml
```

Train the RL agent:
```bash
python -m experiment.run_training --config config/small.yaml --episodes 500
```

Compare every controller (baselines + trained RL agent) across traffic profiles:
```bash
python -m experiment.run_comparison \
    --config config/large.yaml \
    --profiles up_peak down_peak lunch \
    --seeds 1 2 3 4 5 \
    --rl_checkpoint results/checkpoints/large/dqn_final.pt
```

Summarize and rank results:
```bash
python -m analysis.aggregate_results --log_dir results/logs --out_csv results/comparison_summary.csv
```

## Configs

- `config/default.yaml` — baseline parameters, merged as the foundation for all others
- `config/small.yaml` — 1 elevator / 5 floors, short episodes, for fast iteration and debugging
- `config/large.yaml` — 4 elevators / 15 floors, the target benchmark scale

`small.yaml` / `large.yaml` are deep-merged on top of `default.yaml`, so they
only need to declare what differs.

## Traffic profiles

Named arrival patterns (`random`, `up_peak`, `down_peak`, `lunch`,
`interfloor`) live in `experiment/traffic_profiles.yaml` and are referenced
by name from the `--profiles` flag on `run_baseline.py` / `run_comparison.py`.

## Metrics

Every run reports:
- `avg_wait_time_s`, `p90_wait_time_s`, `p95_wait_time_s`
- `avg_travel_time_s`
- `throughput_per_hour`
- `total_stops`

Percentiles matter as much as averages here — tail wait times are usually
what people actually notice and complain about.

## Running tests

```bash
pytest tests/ -v
```

Includes scalability tests that run every baseline controller across
1x5, 2x8, and 4x15 configurations to guard against code that only works
at one building size.

## Known simplifications (documented, not accidental)

- **Movement physics**: constant-velocity model between floors rather
  than full accel/decel kinematics. `acceleration_mps2` in config is
  currently unused — see `simulation/dynamics.py` if you want to upgrade
  this to a trapezoidal velocity profile.
- **Boarding direction inference**: when an elevator opens its doors,
  boarding direction is inferred from which queue (up/down) is
  non-empty at that floor, rather than the elevator's committed
  direction of travel. Fine for now; worth revisiting if you see odd
  behavior with mixed-direction hall calls at the same floor.
- **Action space while moving**: an elevator mid-transit between floors
  ignores newly issued actions until it reaches a floor. This mirrors
  real elevator behavior (a car can't reverse mid-shaft) and simplifies
  the RL action space.