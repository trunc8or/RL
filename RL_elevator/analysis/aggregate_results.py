"""
Combines per-run metric logs (produced by run_baseline.py / run_comparison.py)
into a single comparison table across controllers and traffic profiles.
"""

import glob
import json
import os

import pandas as pd


def load_run_logs(log_dir: str) -> pd.DataFrame:
    """
    Expects one JSON file per run in log_dir, each shaped like:
    {
        "controller": "nearest_car",
        "traffic_profile": "up_peak",
        "n_elevators": 4,
        "n_floors": 15,
        "seed": 42,
        "metrics": {
            "avg_wait_time_s": ...,
            "p90_wait_time_s": ...,
            "p95_wait_time_s": ...,
            "avg_travel_time_s": ...,
            "throughput_per_hour": ...,
            "total_stops": ...
        }
    }
    """
    rows = []
    for path in glob.glob(os.path.join(log_dir, "*.json")):
        with open(path) as f:
            run = json.load(f)
        row = {
            "controller": run["controller"],
            "traffic_profile": run.get("traffic_profile", "unknown"),
            "n_elevators": run.get("n_elevators"),
            "n_floors": run.get("n_floors"),
            "seed": run.get("seed"),
            **run["metrics"],
        }
        rows.append(row)

    if not rows:
        raise FileNotFoundError(f"No run logs found in {log_dir}")
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, group_by=("controller", "traffic_profile")) -> pd.DataFrame:
    """Mean +/- std across seeds for each controller/profile combination."""
    metric_cols = [c for c in df.columns if c not in
                   ("controller", "traffic_profile", "n_elevators", "n_floors", "seed")]

    agg = df.groupby(list(group_by))[metric_cols].agg(["mean", "std"])
    agg.columns = ["_".join(col).strip() for col in agg.columns.values]
    return agg.reset_index()


def rank_controllers(summary_df: pd.DataFrame, metric: str = "avg_wait_time_s_mean") -> pd.DataFrame:
    """Rank controllers best-to-worst on a given metric, per traffic profile."""
    ranked = summary_df.copy()
    ranked["rank"] = ranked.groupby("traffic_profile")[metric].rank(method="min")
    return ranked.sort_values(["traffic_profile", "rank"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", type=str, default="results/logs")
    parser.add_argument("--out_csv", type=str, default="results/comparison_summary.csv")
    parser.add_argument("--rank_metric", type=str, default="avg_wait_time_s_mean")
    args = parser.parse_args()

    df = load_run_logs(args.log_dir)
    summary = summarize(df)
    ranked = rank_controllers(summary, metric=args.rank_metric)

    ranked.to_csv(args.out_csv, index=False)
    print(f"Wrote summary to {args.out_csv}")
    print(ranked.to_string(index=False))