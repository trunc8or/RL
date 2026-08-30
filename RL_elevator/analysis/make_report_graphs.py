"""
Generates the figures for the report:
  1. main_results.png        -- avg wait time per controller, one traffic profile
  2. sensitivity_traffic.png  -- avg wait time across traffic profiles, per controller
  3. sensitivity_capacity.png -- avg wait time across elevator capacity values (optional)

Usage:
    python3 analysis/make_report_graphs.py --csv results/comparison_summary_small.csv --main_profile random
"""

import argparse
import matplotlib.pyplot as plt
import pandas as pd

CONTROLLER_ORDER = ["nearest_car", "fcfs", "zoning", "collective_control", "scan", "rl_agent"]
COLORS = {
    "nearest_car": "#4C72B0", "fcfs": "#DD8452", "zoning": "#55A868",
    "collective_control": "#C44E52", "scan": "#8172B2", "rl_agent": "#CCB974",
}


def plot_main_results(df: pd.DataFrame, profile: str, out_path: str):
    sub = df[df["traffic_profile"] == profile].copy()
    sub["controller"] = pd.Categorical(sub["controller"], categories=CONTROLLER_ORDER, ordered=True)
    sub = sub.sort_values("controller")

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [COLORS.get(c, "#888888") for c in sub["controller"]]
    ax.bar(sub["controller"], sub["avg_wait_time_s_mean"],
           yerr=sub["avg_wait_time_s_std"], capsize=5, color=colors)
    ax.set_ylabel("Average wait time per passenger (s)")
    ax.set_xlabel("Controller")
    ax.set_title(f"Average Wait Time by Controller — {profile} traffic")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_sensitivity_traffic(df: pd.DataFrame, out_path: str,
                               controllers=("nearest_car", "rl_agent", "scan")):
    profile_order = ["up_peak", "random", "down_peak"]
    sub = df[df["controller"].isin(controllers)].copy()
    sub["traffic_profile"] = pd.Categorical(sub["traffic_profile"], categories=profile_order, ordered=True)
    sub = sub.sort_values("traffic_profile")

    fig, ax = plt.subplots(figsize=(8, 5))
    for controller in controllers:
        line = sub[sub["controller"] == controller]
        ax.errorbar(line["traffic_profile"], line["avg_wait_time_s_mean"],
                     yerr=line["avg_wait_time_s_std"], marker="o", capsize=4,
                     label=controller, color=COLORS.get(controller, "#888888"))
    ax.set_ylabel("Average wait time per passenger (s)")
    ax.set_xlabel("Traffic profile")
    ax.set_title("Sensitivity to Traffic Pattern")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path}")


def plot_sensitivity_capacity(csv_path: str, out_path: str,
                                controllers=("nearest_car", "rl_agent", "scan")):
    """Expects a CSV with an extra 'capacity' column -- see step 3 below."""
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(8, 5))
    for controller in controllers:
        line = df[df["controller"] == controller].sort_values("capacity")
        ax.errorbar(line["capacity"], line["avg_wait_time_s_mean"],
                     yerr=line["avg_wait_time_s_std"], marker="o", capsize=4,
                     label=controller, color=COLORS.get(controller, "#888888"))
    ax.set_ylabel("Average wait time per passenger (s)")
    ax.set_xlabel("Elevator capacity (passengers)")
    ax.set_title("Sensitivity to Elevator Capacity")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--main_profile", type=str, default="random")
    parser.add_argument("--capacity_csv", type=str, default=None)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    plot_main_results(df, args.main_profile, "main_results.png")
    plot_sensitivity_traffic(df, "sensitivity_traffic.png")
    if args.capacity_csv:
        plot_sensitivity_capacity(args.capacity_csv, "sensitivity_capacity.png")