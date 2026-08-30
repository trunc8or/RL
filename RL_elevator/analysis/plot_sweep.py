"""
Generic sensitivity-sweep plotter. Combines several aggregate_results.py
output CSVs -- one per value of whatever you swept (arrival rate,
capacity, elevator count, etc.) -- into a single line chart.

Usage example (traffic intensity sweep):
    python3 analysis/plot_sweep.py \
        --csvs results/sweep_load2.csv results/comparison_summary_large.csv results/sweep_load8.csv \
        --values 2 4 8 \
        --xlabel "Arrival rate (passengers/min)" \
        --title "Sensitivity to Traffic Intensity" \
        --out sensitivity_intensity.png \
        --controllers nearest_car scan rl_agent
"""

import argparse
import matplotlib.pyplot as plt
import pandas as pd

COLORS = {
    "nearest_car": "#4C72B0", "fcfs": "#DD8452", "zoning": "#55A868",
    "collective_control": "#C44E52", "scan": "#8172B2", "rl_agent": "#CCB974",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csvs", nargs="+", required=True)
    parser.add_argument("--values", nargs="+", type=float, required=True)
    parser.add_argument("--profile", type=str, default="random")
    parser.add_argument("--controllers", nargs="+",
                         default=["nearest_car", "scan", "rl_agent"])
    parser.add_argument("--xlabel", type=str, required=True)
    parser.add_argument("--title", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    assert len(args.csvs) == len(args.values), "--csvs and --values must be the same length"

    rows = []
    for csv_path, value in zip(args.csvs, args.values):
        df = pd.read_csv(csv_path)
        sub = df[df["traffic_profile"] == args.profile].copy()
        sub["sweep_value"] = value
        rows.append(sub)
    combined = pd.concat(rows, ignore_index=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    for controller in args.controllers:
        line = combined[combined["controller"] == controller].sort_values("sweep_value")
        if line.empty:
            continue
        ax.errorbar(line["sweep_value"], line["avg_wait_time_s_mean"],
                     yerr=line["avg_wait_time_s_std"], marker="o", capsize=4,
                     label=controller, color=COLORS.get(controller, "#888888"))

    ax.set_xlabel(args.xlabel)
    ax.set_ylabel("Average wait time per passenger (s)")
    ax.set_title(args.title)
    ax.legend()
    plt.tight_layout()
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()