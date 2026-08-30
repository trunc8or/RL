import copy
import json
import os
import time

import numpy as np
import yaml


def load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(config_path: str, default_path: str = "config/default.yaml") -> dict:
    base = load_yaml(default_path)
    if os.path.abspath(config_path) == os.path.abspath(default_path):
        return base
    override = load_yaml(config_path)
    return deep_merge(base, override)


def load_traffic_profile(profile_name: str,
                          profiles_path: str = "experiment/traffic_profiles.yaml") -> dict:
    profiles = load_yaml(profiles_path)
    if profile_name not in profiles:
        raise KeyError(
            f"Traffic profile '{profile_name}' not found in {profiles_path}. "
            f"Available: {list(profiles.keys())}"
        )
    return profiles[profile_name]


def set_global_seed(seed: int):
    np.random.seed(seed)
    import random
    random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def save_run_log(log_dir: str, controller_name: str, traffic_profile: str,
                  n_elevators: int, n_floors: int, seed: int, metrics: dict) -> str:
    os.makedirs(log_dir, exist_ok=True)
    timestamp = int(time.time() * 1000)
    filename = f"{controller_name}_{traffic_profile}_seed{seed}_{timestamp}.json"
    path = os.path.join(log_dir, filename)

    payload = {
        "controller": controller_name,
        "traffic_profile": traffic_profile,
        "n_elevators": n_elevators,
        "n_floors": n_floors,
        "seed": seed,
        "metrics": metrics,
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return path