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

elevator_rl/
    config/ # building/elevator/traffic/reward parameters (YAML)
    simulation/ # core simulation: Building, Elevator, Passenger, ElevatorEnv
    controllers/ # dispatch policies -- baselines and RL agent
        baselines/ # nearest_car, fcfs, zoning, collective_control, scan
        rl/ # DQN agent, training loop, network + replay buffer
    experiment/ # entrypoints: run_baseline, run_training, run_comparison
    analysis/ # aggregate run logs + generate all report figures
    tests/ # pytest suite
    results/ # logs / checkpoints / plots (generated, not checked in)


    
## Quick start

Run a single baseline controller:
```bash
python3 -m experiment.run_baseline --controller nearest_car --config config/small.yaml
```

Train the RL agent. `--episode_length_s` overrides simulation length for faster
training; `--profiles` accepts one or more traffic profiles (more than one
rotates a random profile each episode); `--checkpoint_interval` saves interim
checkpoints (`dqn_episode<N>.pt`) in addition to `dqn_final.pt`:
```bash
python3 -m experiment.run_training --config config/large.yaml \
    --episodes 900 --episode_length_s 600 --checkpoint_interval 150 \
    --profiles random up_peak down_peak
```
This also writes `results/checkpoints/<scale>/reward_log.csv` (every episode's
reward and epsilon) for plotting the learning curve. `dqn_final.pt` is not
simply the last episode's network -- training tracks a fixed-seed greedy
evaluation every 50 episodes and saves whichever checkpoint scored best,
so a single unlucky final episode can't corrupt the saved model.

Compare every controller (baselines + trained RL agent) across traffic profiles:
```bash
python3 -m experiment.run_comparison \
    --config config/large.yaml \
    --profiles up_peak down_peak random \
    --seeds 1 2 3 \
    --rl_checkpoint results/checkpoints/large/dqn_final.pt
```
**Clear `results/logs/<scale>/*.json` before each fresh comparison run** --
`aggregate_results.py` globs every JSON in that folder, so stale logs from
earlier runs silently get mixed into new aggregates otherwise.

## Generating report figures

All of these read from `aggregate_results.py`'s output CSV or from
`reward_log.csv` -- no new simulation needed if you already have the data.

```bash
python3 -m analysis.aggregate_results --log_dir results/logs/large --out_csv results/comparison_summary_large.csv

# Main results bar chart + traffic-profile-shape sensitivity chart
python3 analysis/make_report_graphs.py --csv results/comparison_summary_large.csv --main_profile random

# Wait time / travel time / throughput side by side, one profile
python3 analysis/plot_multi_metric.py --csv results/comparison_summary_large.csv --profile random

# Training reward over episodes (raw + rolling average)
python3 analysis/plot_learning_curve.py --csv results/checkpoints/large/reward_log.csv --out learning_curve.png

# Generic sweep chart -- combine several summary CSVs (one per swept value)
# into a single line chart. Used for traffic-intensity and capacity sweeps.
python3 analysis/plot_sweep.py \
    --csvs results/sweep_cap6.csv results/sweep_cap10.csv results/sweep_cap14.csv \
    --values 6 10 14 --xlabel "Elevator capacity (passengers)" \
    --title "Sensitivity to Elevator Capacity" --out sensitivity_capacity.png \
    --controllers nearest_car scan rl_agent
```

## Configs

- `config/default.yaml` — baseline parameters, merged as the foundation for all others
- `config/small.yaml` — 1 elevator / 5 floors, short episodes, for fast iteration and debugging
- `config/large.yaml` — 4 elevators / 15 floors, the target benchmark scale

`small.yaml` / `large.yaml` are deep-merged on top of `default.yaml`. When
creating a variant config (e.g. for a capacity sweep), copy the full contents
of the base file rather than writing a partial override -- a partial file
merges against `default.yaml`, not `large.yaml`, and will silently produce
the wrong building size.

## Traffic profiles

Named arrival patterns live in `experiment/traffic_profiles.yaml` and are
referenced by name via `--profiles`: `random`, `up_peak`, `down_peak`,
`lunch`, `interfloor`, plus `random_low` / `random_high` (reduced/increased
arrival rate variants of `random`, used for the traffic-intensity sensitivity
sweep).

## Metrics

Every run reports:
- `avg_wait_time_s`, `p90_wait_time_s`, `p95_wait_time_s`
- `avg_travel_time_s`
- `throughput_per_hour`

Percentiles matter as much as averages here — tail wait times are usually
what people actually notice and complain about.

## Running tests

```bash
pytest tests/ -v
```

Includes scalability tests that run every baseline controller across
1x5, 2x8, and 4x15 configurations to guard against code that only works
at one building size.

## Known simplifications and findings (documented, not accidental)

- **Movement physics**: constant-velocity model between floors rather
  than full accel/decel kinematics. `acceleration_mps2` in config is
  currently unused.
- **Boarding direction inference**: when an elevator opens its doors,
  boarding direction is inferred from which queue (up/down) is
  non-empty at that floor, rather than the elevator's committed
  direction of travel.
- **Multi-elevator coordination is non-stationary for a shared network.**
  All elevators share one `QNetwork`, conditioned on elevator index. This
  works cleanly at 1-elevator scale, but at 4 elevators each car's optimal
  behavior depends on the others' evolving policy, which is a known source
  of training instability distinct from ordinary hyperparameter tuning.
  Lowering the learning rate (1e-3 -> 1e-4) and adding gradient-norm
  clipping (max_norm=10.0) were both necessary to prevent Q-value
  divergence at the 4x15 scale that did not occur at 1x5.
  Training reward stabilizing does not guarantee per-traffic-profile
  performance is good -- when training rotates across multiple traffic
  profiles, a healthy-looking average reward can hide poor performance on
  a specific profile (e.g. up_peak), since good and bad episodes from
  different profiles get averaged together in the printed log.
