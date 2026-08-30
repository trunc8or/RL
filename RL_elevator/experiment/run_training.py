"""
Train the RL controller. Wraps controllers.rl.train so all experiment
entrypoints live together, while keeping training logic colocated with
the rest of the RL code in controllers/rl/.

Usage:
    python3 -m experiment.run_training --config config/large.yaml --episodes 600 \
        --profiles random up_peak down_peak
"""

import argparse

from controllers.rl.train import train
from experiment.utils import load_config, load_traffic_profile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/small.yaml")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--profiles", nargs="+", default=None,
                         help="One or more traffic profile names. If more than one is "
                              "given, a random profile is picked fresh each episode so "
                              "the agent learns to generalize across traffic patterns "
                              "instead of specializing to just one.")
    parser.add_argument("--checkpoint_interval", type=int, default=100)
    parser.add_argument("--episode_length_s", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)

    profile_names = args.profiles or [config["traffic"].get("profile", "random")]
    traffic_profiles = []
    for name in profile_names:
        profile = load_traffic_profile(name)
        traffic_profiles.append({**config["traffic"], **profile, "profile": name})

    # Set the initial traffic config to the first profile; train() will
    # rotate through all of them episode-by-episode if more than one was given.
    config["traffic"] = traffic_profiles[0]

    if args.episode_length_s is not None:
        config["simulation"]["episode_length_s"] = args.episode_length_s

    train(config, n_episodes=args.episodes, checkpoint_interval=args.checkpoint_interval,
          traffic_profiles=traffic_profiles if len(traffic_profiles) > 1 else None)


if __name__ == "__main__":
    main()