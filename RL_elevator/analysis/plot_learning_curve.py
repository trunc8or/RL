"""
Plots the training reward curve (raw + rolling average) from the CSV
logged automatically by controllers/rl/train.py.

Usage:
    python3 analysis/plot_learning_curve.py --csv results/checkpoints/large/reward_log.csv --out learning_curve.png
"""

import argparse
import matplotlib.pyplot as plt
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--csv", type=str, required=True)
parser.add_argument("--out", type=str, default="learning_curve.png")
parser.add_argument("--window", type=int, default=25, help="Rolling average window size")
args = parser.parse_args()

df = pd.read_csv(args.csv)
df["reward_smoothed"] = df["reward"].rolling(window=args.window, min_periods=1).mean()

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(df["episode"], df["reward"], color="#CCB974", alpha=0.3, linewidth=0.8, label="Raw episode reward")
ax.plot(df["episode"], df["reward_smoothed"], color="#4C72B0", linewidth=2,
        label=f"{args.window}-episode rolling average")
ax.set_xlabel("Episode")
ax.set_ylabel("Episode reward")
ax.set_title("RL Agent Training Progress")
ax.legend()
plt.tight_layout()
fig.savefig(args.out, dpi=150)
plt.close(fig)
print(f"Wrote {args.out}")