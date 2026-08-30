import argparse

from controllers.baselines import BASELINE_REGISTRY
from controllers.rl.agent import RLAgentController
from experiment.run_baseline import run_single_episode
from experiment.utils import load_config, load_traffic_profile, save_run_log
from simulation.env import ElevatorEnv


def build_controllers(n_elevators, n_floors, run_config, rl_checkpoint: str | None):
    controllers = {
        name: cls(n_elevators, n_floors, config=run_config)
        for name, cls in BASELINE_REGISTRY.items()
    }
    if rl_checkpoint:
        controllers["rl_agent"] = RLAgentController(
            n_elevators, n_floors, config=run_config, checkpoint_path=rl_checkpoint
        )
    return controllers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--profiles", nargs="+", default=["random", "up_peak", "down_peak"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--rl_checkpoint", type=str, default=None)
    parser.add_argument("--log_dir", type=str, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    n_elevators = config["building"]["n_elevators"]
    n_floors = config["building"]["n_floors"]
    log_dir = args.log_dir or config.get("logging", {}).get("log_dir", "results/logs")

    results_summary = []

    for profile_name in args.profiles:
        traffic_profile = load_traffic_profile(profile_name)
        run_config = dict(config)
        run_config["traffic"] = {**config["traffic"], **traffic_profile, "profile": profile_name}

        env = ElevatorEnv(run_config)
        controllers = build_controllers(n_elevators, n_floors, run_config, args.rl_checkpoint)

        for controller_name in controllers.keys():
            for seed in args.seeds:
                controller = build_controllers(n_elevators, n_floors, run_config,
                                                 args.rl_checkpoint)[controller_name]
                metrics = run_single_episode(env, controller, seed)

                save_run_log(
                    log_dir=log_dir,
                    controller_name=controller_name,
                    traffic_profile=profile_name,
                    n_elevators=n_elevators,
                    n_floors=n_floors,
                    seed=seed,
                    metrics=metrics,
                )
                results_summary.append((controller_name, profile_name, seed,
                                         metrics.get("avg_wait_time_s")))

    print("\n=== Comparison run complete ===")
    print(f"{'controller':<20} {'profile':<12} {'seed':<6} {'avg_wait_time_s':>16}")
    for controller_name, profile_name, seed, avg_wait in results_summary:
        avg_wait_str = f"{avg_wait:.2f}" if avg_wait is not None else "n/a"
        print(f"{controller_name:<20} {profile_name:<12} {seed:<6} {avg_wait_str:>16}")

    print(f"\nLogs written to {log_dir}. Run analysis/aggregate_results.py next to summarize.")


if __name__ == "__main__":
    main()