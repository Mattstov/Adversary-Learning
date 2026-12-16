"""Two bar charts: win rate and estimated downtime on the unseen sizes (4, 6, 8, 12 hosts).

Uses only compare_results.csv (from run_compare.py); nothing is re-simulated.
Downtime is an estimate: restores per game x the 6 time units a Restore takes,
assuming the host is unavailable meanwhile (the simulator does not model that).

Usage (from inside defender_gym/): python plot_downtime.py
Saves charts/downtime_bars_<MM>_<DD>.png
"""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")  # save to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np

from env import DEFENDER_DURATIONS, RESTORE, chart_path

UNSEEN = (4, 6, 8, 12)
# key in the CSV -> (label on the chart, colour), left to right
BARS = {"raw breach": ("Raw\nbreach", "#404040"), "cost eased in": ("Cost\neased in", "#0571b0"),
        "strict cost": ("Strict\ncost", "#92c5de"), "sweep": ("Sweep\nscript", "#f4a582"),
        "none": ("No\ndefense", "#ca0020")}

# (approach, seed) -> one (win %, downtime) per unseen size
points = defaultdict(list)
with open("compare_results.csv", newline="") as f:
    for r in csv.DictReader(f):
        if int(r["size"]) in UNSEEN:
            downtime = float(r["restores"]) * DEFENDER_DURATIONS[RESTORE]
            points[r["approach"], r["seed"]].append((float(r["win"]), downtime))

fig, axes = plt.subplots(1, 2, figsize=(13, 6))
panels = [("Win rate (higher is better)", "{:.0f}%"),
          ("Estimated downtime (lower is better)", "{:.0f}")]
for col, (ax, (title, fmt)) in enumerate(zip(axes, panels)):
    for x, (key, (label, color)) in enumerate(BARS.items()):
        seeds = np.array([np.mean(v, axis=0)[col] for (a, _), v in points.items() if a == key])
        mean = seeds.mean()
        ax.bar(x, mean, color=color)
        ax.text(x, mean + 1.5, fmt.format(mean), ha="center", va="bottom", fontsize=18, fontweight="bold")
        print(f"{title[:8]} {key:<14} {mean:.1f}")
    ax.set_title(title, fontsize=17, pad=14)
    ax.set_xticks(range(len(BARS)))
    ax.set_xticklabels([label for label, _ in BARS.values()], fontsize=13)
    ax.set_yticks([])
    ax.set_ylim(0, 100 if col == 0 else 82)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

fig.suptitle("Unseen network sizes (4 to 12 hosts)", fontsize=19)
fig.text(0.5, 0.02, "Average of 3 seeds. Downtime = restores x 6 time units per game (an estimate).",
         ha="center", fontsize=11)
fig.tight_layout(rect=(0, 0.05, 1, 0.97), w_pad=5)
out = chart_path("downtime_bars")
fig.savefig(out, dpi=150)
print("Saved", out)
