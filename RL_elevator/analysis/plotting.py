"""
Plotting helpers for controller comparisons. Kept separate from
aggregate_results.py so you can regenerate plots without recomputing stats.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid")


def plot_metric_by_controller(summary_df: pd.DataFrame, metric: str, out_path: str,
                                traffic_profile: str | None = None, title: str | None = None):
    """Bar chart of a metric (mean +/- std) across controllers, optionally
    filtered to one traffic profile."""
    df = summary_df.copy()
    if traffic_profile:
        df = df[df["traffic_profile"] == traffic_profile]

    mean_col, std_col = f"{metric}_mean", f"{metric}_std"

    fig, ax = plt.subplots(figsize=(8, 5))
    order = df.sort_values(mean_col)["controller"]
    sns.barplot(
        data=df, x="controller", y=mean_col, order=order,
        yerr=df.set_index("controller").loc[order, std_col].values,
        ax=ax,
    )
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_xlabel("Controller")
    ax.set_title(title or f"{metric} by controller" + (f" ({traffic_profile})" if traffic_profile else ""))
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_wait_time_distribution(raw_wait_times: dict[str, list[float]], out_path: str):
    """
    Overlaid distribution (e.g. violin or KDE) of individual passenger wait
    times per controller. raw_wait_times: {controller_name: [wait_time, ...]}
    Useful for seeing tail behavior that averages hide.
    """
    rows = []
    for controller, waits in raw_wait_times.items():
        rows.extend({"controller": controller, "wait_time_s": w} for w in waits)
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.violinplot(data=df, x="controller", y="wait_time_s", ax=ax, cut=0)
    ax.set_title("Passenger wait time distribution by controller")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_scalability_curve(scalability_df: pd.DataFrame, metric: str, out_path: str):
    """
    Line plot of a metric vs. building size (e.g. n_floors or n_elevators),
    one line per controller — shows how gracefully each approach degrades
    as you scale toward 4 elevators / 15 floors.
    Expects columns: controller, n_elevators (or n_floors), <metric>_mean
    """
    x_col = "n_floors" if "n_floors" in scalability_df.columns else "n_elevators"
    mean_col = f"{metric}_mean"

    fig, ax = plt.subplots(figsize=(8, 5))
    for controller, group in scalability_df.groupby("controller"):
        group_sorted = group.sort_values(x_col)
        ax.plot(group_sorted[x_col], group_sorted[mean_col], marker="o", label=controller)

    ax.set_xlabel(x_col.replace("_", " "))
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_title(f"{metric} vs. {x_col}")
    ax.legend()
    plt.tight_layout()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)