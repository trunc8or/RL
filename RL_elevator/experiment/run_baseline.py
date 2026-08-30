import argparse

from controllers.baselines import BASELINE_REGISTRY
from experiment.utils import load_config, load_traffic_profile, save_run_log, set_global_seed
from simulation.env import ElevatorEnv
from simulation.metrics import compute_episode_metrics


def run_single_episode(env, controller, seed: int) -> dict:
    set_global_seed(seed)
    state = env.reset(seed=seed)
    controller.reset()

    done = False
    episode_log = []

    while not done:
        actions = controller.select_action(state)
        next_state, reward, done, info = env.step(actions)
        episode_log.append(info)
        state = next_state

    return compute_episode_metrics(episode_log)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", type=str, required=True,
                         choices=list(BASELINE_REGISTRY.keys()))
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--profiles", nargs="+", default=["random"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--log_dir", type=str, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    n_elevators = config["building"]["n_elevators"]
    n_floors = config["building"]["n_floors"]
    log_dir = args.log_dir or config.get("logging", {}).get("log_dir", "results/logs")

    controller_cls = BASELINE_REGISTRY[args.controller]

    for profile_name in args.profiles:
        traffic_profile = load_traffic_profile(profile_name)
        run_config = dict(config)
        run_config["traffic"] = {**config["traffic"], **traffic_profile, "profile": profile_name}

        env = ElevatorEnv(run_config)

        for seed in args.seeds:
            controller = controller_cls(n_elevators, n_floors, config=run_config)
            metrics = run_single_episode(env, controller, seed)

            path = save_run_log(
                log_dir=log_dir,
                controller_name=args.controller,
                traffic_profile=profile_name,
                n_elevators=n_elevators,
                n_floors=n_floors,
                seed=seed,
                metrics=metrics,
            )
            print(f"[{args.controller} | {profile_name} | seed {seed}] "
                  f"avg_wait={metrics.get('avg_wait_time_s', 'n/a'):.2f}s -> {path}")


if __name__ == "__main__":
    main()