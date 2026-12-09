"""The comparison graphs for slides, each as two images to place side by side:

    charts/comparison test/<name>_graph.png    the graph, with no legend on it
    charts/comparison test/<name>_legend.png   its legend, the same height

Every graph is 1600 x 1000 pixels and every legend 600 x 1000. Uses only
compare_results.csv and the final runs' training logs; nothing is re-simulated.

Usage (from inside defender_gym/): python make_comparison_slides.py
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")  # save to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from env import DEFENDER_DURATIONS, RESTORE
from run_compare import ARMS, SEEDS, SIZES, UNSEEN, run_dir

FOLDER = "charts/comparison test"
GRAPH_SIZE, LEGEND_SIZE, DPI = (8, 5), (3, 5), 200
# key in the CSV -> (name in the legend, colour, line style, marker)
STYLE = {"raw breach": ("Raw breach", "#404040", "-", "o"),
         "cost eased in": ("Cost eased in", "#0571b0", "-", "o"),
         "strict cost": ("Strict cost", "#92c5de", "-", "o"),
         "sweep": ("Sweep script", "#f4a582", "--", "o"),
         "none": ("No defense", "#ca0020", ":", "o")}
plt.rcParams.update({"font.size": 13, "axes.titlesize": 16, "axes.titlepad": 12})

with open("compare_results.csv", newline="") as f:
    ROWS = list(csv.DictReader(f))


def values(key, size, column):
    """One value per seed (a single one for the scripted baselines)."""
    return np.array([float(r[column]) for r in ROWS
                     if r["approach"] == key and int(r["size"]) == size])


def line_handle(key):
    name, color, style, marker = STYLE[key]
    return Line2D([], [], color=color, linestyle=style, marker=marker, linewidth=2.5, label=name)


def save(name, fig, handles, note):
    """Save the graph, then its legend (with a short note under it)."""
    fig.tight_layout()
    fig.savefig(f"{FOLDER}/{name}_graph.png", dpi=DPI)
    plt.close(fig)
    legend = plt.figure(figsize=LEGEND_SIZE)
    legend.legend(handles=handles, loc="center", frameon=False, fontsize=14,
                  handlelength=2.2, labelspacing=1.1)
    legend.text(0.5, 0.08, note, ha="center", va="bottom", fontsize=10.5, color="#444444")
    legend.savefig(f"{FOLDER}/{name}_legend.png", dpi=DPI)
    plt.close(legend)
    print(f"Saved {name}_graph.png and {name}_legend.png")


def by_size(name, column, title, ylabel, top=None):
    fig, ax = plt.subplots(figsize=GRAPH_SIZE)
    for key, (_, color, style, marker) in STYLE.items():
        seeds = [values(key, s, column) for s in SIZES]
        ax.plot(SIZES, [v.mean() for v in seeds], color=color, linestyle=style, marker=marker,
                linewidth=2.5)
        ax.fill_between(SIZES, [v.min() for v in seeds], [v.max() for v in seeds],
                        color=color, alpha=0.18, linewidth=0)
    ax.axvspan(14, 36, color="#000000", alpha=0.06, linewidth=0)
    ax.set_title(title)
    ax.set_xlabel("hosts in the network")
    ax.set_ylabel(ylabel)
    ax.set_xscale("log", base=2)
    ax.set_xticks(SIZES)
    ax.set_xticklabels(SIZES)
    ax.set_xlim(3.6, 36)
    ax.set_ylim(bottom=-0.4 if column == "false_restores" else 0, top=top)
    handles = [line_handle(k) for k in STYLE]
    handles.append(Patch(color="#000000", alpha=0.1, label="Trained sizes"))
    note = "Colored band: lowest to\nhighest of 3 seeds"
    if column == "false_restores":
        note = "Sweep and no defense\nare both 0 (overlapping)\n\n" + note
    save(name, fig, handles, note)


def training():
    fig, ax = plt.subplots(figsize=GRAPH_SIZE)
    for key in ARMS:
        _, color, style, _ = STYLE[key]
        curves = []
        for seed in SEEDS:
            log = np.genfromtxt(f"{run_dir(key, seed)}/training_log.csv", delimiter=",", skip_header=1)
            curves.append(100 * np.convolve(log[:, 2] == 0, np.ones(250) / 250, mode="valid"))
        curves = np.array(curves)
        x = np.arange(250, 250 + curves.shape[1])
        ax.plot(x, curves.mean(axis=0), color=color, linestyle=style, linewidth=2)
        ax.fill_between(x, curves.min(axis=0), curves.max(axis=0), color=color, alpha=0.18, linewidth=0)
    ax.axvspan(1000, 3000, color="#e6ab02", alpha=0.12, linewidth=0)
    ax.set_title("Win rate during training")
    ax.set_xlabel("training game")
    ax.set_ylabel("win % (previous 250 games)")
    ax.set_ylim(0, 100)
    handles = [Line2D([], [], color=STYLE[k][1], linewidth=3, label=STYLE[k][0]) for k in ARMS]
    handles.append(Patch(color="#e6ab02", alpha=0.25, label="Penalty rising\n(eased in only)"))
    save("training", fig, handles, "Colored band: lowest to\nhighest of 3 seeds")


def unseen_bars(name, title, ylabel, value, fmt, note):
    """Average over the unseen sizes, one bar per approach."""
    fig, ax = plt.subplots(figsize=GRAPH_SIZE)
    means = [np.mean([np.mean(value(k, s)) for s in UNSEEN]) for k in STYLE]
    for x, (key, mean) in enumerate(zip(STYLE, means)):
        ax.bar(x, mean, color=STYLE[key][1])
        ax.annotate(fmt.format(mean), (x, mean), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=18, fontweight="bold")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks([])
    ax.set_ylim(0, max(means) * 1.15)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    save(name, fig, [Patch(color=STYLE[k][1], label=STYLE[k][0]) for k in STYLE], note)


if __name__ == "__main__":
    os.makedirs(FOLDER, exist_ok=True)
    by_size("win_rate", "win", "Win rate by network size", "win % (higher is better)", top=100)
    by_size("breach_exposure", "exposure", "Breach exposure by network size",
            "exposure, 0 to 1 (lower is better)")
    by_size("false_restores", "false_restores", "False restores by network size",
            "per game (lower is better)")
    training()
    unseen_bars("unseen_win_rate", "Win rate on unseen sizes (4 to 12 hosts)",
                "win % (higher is better)", lambda k, s: values(k, s, "win"), "{:.0f}%",
                "Average of 3 seeds")
    unseen_bars("unseen_downtime", "Estimated downtime on unseen sizes",
                "time units per game (lower is better)",
                lambda k, s: values(k, s, "restores") * DEFENDER_DURATIONS[RESTORE], "{:.0f}",
                "Average of 3 seeds\nEstimate: restores x 6\ntime units")
