"""Grouped bar chart of the big-network comparison, with the legend saved separately.

Reads compare_results_big.csv (written by run_compare_big.py). Saves, into
charts/separate/, with today's date:
    bars_big_<MM>_<DD>.png    win % and false restores side by side, no legend
    legend_big_<MM>_<DD>.png  the legend on its own

Run from defender_gym/ with the venv active:
    python make_big_bars.py
"""
import csv
import datetime
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC = "compare_results_big.csv"
OUT = "charts/separate"
ORDER = ["none", "sweep", "raw breach", "cost eased in", "strict cost"]
COLORS = {"none": "#ca0020", "sweep": "#f4a582", "raw breach": "#404040",
          "cost eased in": "#0571b0", "strict cost": "#92c5de"}
METRICS = [("win", "Win % (higher is better)"),
           ("false_restores", "False restores per game (lower is better)")]

rows = list(csv.DictReader(open(SRC)))
sizes = sorted({int(r["size"]) for r in rows})
today = datetime.date.today().strftime("%m_%d")
os.makedirs(OUT, exist_ok=True)


def values(label, size, key):
    return np.array([float(r[key]) for r in rows
                     if r["approach"] == label and int(r["size"]) == size])


def draw_bars(ax, key, title):
    n = len(ORDER)
    width = 0.8 / n
    x = np.arange(len(sizes))
    for i, label in enumerate(ORDER):
        means, lo, hi = [], [], []
        for s in sizes:
            v = values(label, s, key)
            m = v.mean()
            means.append(m)
            lo.append(m - v.min())   # error bar: seed range
            hi.append(v.max() - m)
        ax.bar(x + (i - (n - 1) / 2) * width, means, width, color=COLORS[label],
               yerr=[lo, hi], capsize=3, error_kw=dict(lw=1))
    ax.set_xticks(x, [f"{s} hosts" for s in sizes])
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


# Main chart: no legend
fig, axes = plt.subplots(1, len(METRICS), figsize=(5.5 * len(METRICS), 4.8))
for ax, (key, title) in zip(axes, METRICS):
    draw_bars(ax, key, title)
axes[0].set_ylim(0, 100)
fig.suptitle("Unseen networks vs greedy attacker (bars = mean over 5 seeds, lines = seed range)")
fig.tight_layout()
out = f"{OUT}/bars_big_{today}.png"
fig.savefig(out, dpi=150)
print("Saved", out)

# Legend on its own
handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[label]) for label in ORDER]
fig, ax = plt.subplots(figsize=(8, 0.6))
ax.axis("off")
ax.legend(handles, ORDER, ncol=len(ORDER), loc="center", frameon=False)
out = f"{OUT}/legend_big_{today}.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print("Saved", out)
