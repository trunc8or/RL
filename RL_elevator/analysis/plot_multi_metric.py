"""
Three-panel summary figure: average wait time, average travel time, and
throughput, each with error bars, for every controller -- one traffic
profile. Reuses the CSV already produced by analysis/aggregate_results.py,
no new simulation runs needed.

Usage:
    python3 analysis/plot_multi_metric.py --csv results/comparison_summary_large.csv --profile random
"""

import argparse
import matplotlib.pyplot as plt
import pandas as pd

CONTROLLER_ORDER = ["nearest_car", "fcfs", "zoning", "collective_control", "scan", "rl_agent"]
COLORS = {
    "nearest_car": "#4C72B0", "fcfs": "#DD8452", "zoning": "#55A868",
    "collective_control": "#C44E52", "scan": "#8172B2", "rl_agent": "#CCB974",
}

METRICS = [
    ("avg_wait_time_s", "Average Wait Time (s)"),
    ("avg_travel_time_s", "Average Travel Time (s)"),
    ("throughput_per_hour", "Throughput (passengers/hr)"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--profile", type=str, default="random")
    parser.add_argument("--out", type=str, default="multi_metric_summary.png")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    sub = df[df["traffic_profile"] == args.profile].copy()
    sub["controller"] = pd.Categorical(sub["controller"], categories=CONTROLLER_ORDER, ordered=True)
    sub = sub.sort_values("controller")
    colors = [COLORS.get(c, "#888888") for c in sub["controller"]]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, (metric, label) in zip(axes, METRICS):
        mean_col, std_col = f"{metric}_mean", f"{metric}_std"
        ax.bar(sub["controller"], sub[mean_col], yerr=sub[std_col], capsize=4, color=colors)
        ax.set_title(label)
        ax.set_xlabel("Controller")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    fig.suptitle(f"Performance Summary — {args.profile} traffic", fontsize=14)
    plt.tight_layout()
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()