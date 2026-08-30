"""
Aggregates per-tick info dicts (produced by ElevatorEnv.step) into the
summary metrics dict consumed by analysis/aggregate_results.py.
"""

import numpy as np


def compute_episode_metrics(episode_log: list[dict]) -> dict:
    """
    episode_log: list of info dicts, one per env.step() call, each shaped:
        {
            "time": float,
            "boarded_wait_times": list[float],   # wait times of passengers who boarded this tick
            "exited_travel_times": list[float],  # travel times of passengers delivered this tick
            "stops": int,                         # number of elevators that opened doors this tick
        }
    """
    all_wait_times = []
    all_travel_times = []
    total_stops = 0

    for info in episode_log:
        all_wait_times.extend(info.get("boarded_wait_times", []))
        all_travel_times.extend(info.get("exited_travel_times", []))
        total_stops += info.get("stops", 0)

    episode_duration_s = episode_log[-1]["time"] if episode_log else 0.0
    n_delivered = len(all_travel_times)

    def pctl(values, p):
        return float(np.percentile(values, p)) if values else 0.0

    return {
        "avg_wait_time_s": float(np.mean(all_wait_times)) if all_wait_times else 0.0,
        "p90_wait_time_s": pctl(all_wait_times, 90),
        "p95_wait_time_s": pctl(all_wait_times, 95),
        "avg_travel_time_s": float(np.mean(all_travel_times)) if all_travel_times else 0.0,
        "throughput_per_hour": (n_delivered / episode_duration_s * 3600.0)
                                 if episode_duration_s > 0 else 0.0,
        "total_stops": total_stops,
        "n_passengers_delivered": n_delivered,
        "n_passengers_still_waiting_or_aboard": len(all_wait_times) - n_delivered,
    }