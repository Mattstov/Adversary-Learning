"""Presentation charts: no legend in any chart image, each legend exported as its
own table image. Nothing is re-simulated.

Sources:
    size charts      the tables printed by run_sizes.py (sizes_*_tmp.txt)
    training curves  runs/<run>/training_log.csv
    other charts     the existing PNGs in charts/, with the legend box erased
                     (only valid where the box covered no data; checked for the
                     files listed in STRIP)

Everything goes to charts/separate/. Chart legends are legend_*.png or
<size chart name>_legend.png. The size tables are also copied to
<name>.csv, so the numbers survive if the .txt logs are deleted.

Usage (from inside defender_gym/, with the venv active):
    python replot.py
"""
import csv
import glob
import os
import re
import shutil

import matplotlib
matplotlib.use("Agg")  # save to a file, no window needed
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

from trainer import moving_average

OUT = "charts/separate"
# log file -> (chart name matching the original in charts/, attacker)
SIZE_LOGS = {
    "sizes_200_tmp.txt": ("sizes_greedy_12_01_3", "greedy"),
    "sizes_new_tmp.txt": ("sizes_greedy_12_01_4", "greedy"),
    "sizes_greedy_1k_tmp.txt": ("sizes_greedy_12_01_5", "greedy"),
    "sizes_random_tmp.txt": ("sizes_random_12_01", "random"),
    "sizes_random_1k_tmp.txt": ("sizes_random_12_01_2", "random"),
}
# existing chart in charts/ -> how many legend boxes it has
STRIP = {
    "exposure_over_time_small_12_01": 1,
    "exposure_over_time_medium_12_01": 1,
    "defender_vs_greedy_12_01_4": 2,
    "defender_vs_greedy_small_12_01_4": 1,
    "defender_vs_random_12_01": 2,
    "defender_vs_random_small_12_01": 1,
    "attacker_vs_none_12_01": 2,
    "attacker_vs_none_small_12_01": 1,
    "defender_baselines_12_01": 1,
    "breached_bar_small_12_01": 0,
    "breached_bar_medium_12_01": 0,
}
BASE_COLORS = {"none": "#ca0020", "sweep": "#f4a582", "untrained": "#bababa"}
RUN_COLORS = ["#404040", "#0571b0", "#92c5de", "#7b3294"]

NONE = "No defense"
SWEEP = "Scripted: checks sensitive hosts in turn, restores any that alert"
UNTRAINED = "Learned network with random weights"
DESCRIPTIONS = {
    "none": NONE,
    "sweep": SWEEP,
    "untrained": UNTRAINED,
    "small8": "Trained on 8 hosts, 2,000 episodes, before the alert rule",
    "old8": "Trained on 8 hosts, 2,000 episodes, before the alert rule",
    "mixed": "Trained on 4-12 hosts, 2,000 episodes, before the alert rule",
    "oldmix": "Trained on 4-12 hosts, 2,000 episodes, before the alert rule",
    "newmix": "Trained on 4-12 hosts, 3,000 episodes, with the alert rule",
    "newlarge": "Trained on 12/16/24 hosts, 3,000 episodes, with the alert rule",
    "large3k": "Trained on 12/16/24 hosts, 3,000 episodes, with the alert rule",
    "large1k": "Trained on 12/16/24 hosts, 1,000 episodes, with the alert rule",
}


def legend_table(rows, path):
    """rows: (name, colour, line style, marker, description)."""
    n = len(rows) + 1                      # +1 for the header
    fig = plt.figure(figsize=(9, 0.42 * n))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 9)
    ax.set_ylim(0, n)
    ax.axis("off")
    for x, text in [(0.15, "line"), (1.15, "name"), (3.0, "what it is")]:
        ax.text(x, n - 0.5, text, weight="bold", va="center")
    ax.axhline(n - 1, color="black", linewidth=1)
    for i, (name, color, style, marker, description) in enumerate(rows):
        y = n - 1.5 - i
        ax.add_line(Line2D([0.15, 0.5, 0.85], [y] * 3, color=color, linestyle=style,
                           marker=marker, markevery=[1], linewidth=3, markersize=8))
        ax.text(1.15, y, name, va="center")
        ax.text(3.0, y, description, va="center")
        ax.axhline(y - 0.5, color="#dddddd", linewidth=0.8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def read_log(path):
    """{"score": {label: [..]}, "win": {label: [..]}}, plus the host sizes."""
    tables, sizes, current = {"score": {}, "win": {}}, [], None
    for line in open(path):
        words = line.split()
        if line.startswith("normalized score"):
            current = "score"
        elif line.startswith("win %"):
            current = "win"
        elif line.startswith("false restores"):
            current = None
        elif current and words and words[0] == "hosts":
            sizes = [int(w) for w in words[1:]]
        elif current and sizes and len(words) == len(sizes) + 1:
            tables[current][words[0]] = [float(w) for w in words[1:]]
    return sizes, tables


def write_table(path, sizes, tables):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "defender"] + sizes)
        for metric, rows in tables.items():
            for label, values in rows.items():
                w.writerow([metric, label] + values)


def read_table(path):
    tables = {"score": {}, "win": {}}
    with open(path) as f:
        rows = list(csv.reader(f))
    for metric, label, *values in rows[1:]:
        tables[metric][label] = [float(v) for v in values]
    return [int(s) for s in rows[0][2:]], tables


def size_chart(name, attacker, sizes, tables):
    labels = list(tables["score"])
    runs = [l for l in labels if l not in BASE_COLORS]
    colors = {**BASE_COLORS, **{l: RUN_COLORS[i % len(RUN_COLORS)] for i, l in enumerate(runs)}}
    panels = [("score", "normalized score by network size (0 = none, 1 = sweep)", "score"),
              ("win", "win % by network size", "win %")]

    def draw(ax, key, title, ylabel):
        for label in labels:
            ax.plot(sizes, tables[key][label], marker="o", color=colors[label])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("hosts")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes)
        ax.set_xticklabels(sizes)

    for key, title, ylabel in panels:
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        draw(ax, key, f"{title}\nvs {attacker} attacker, 200 episodes each", ylabel)
        fig.tight_layout()
        fig.savefig(f"{OUT}/{name}_{key}.png", dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, panel in zip(axes, panels):
        draw(ax, *panel)
    fig.suptitle(f"Defenders vs {attacker} attacker across network sizes (200 episodes each)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}_combined.png", dpi=150)
    plt.close(fig)

    legend_table([(l, colors[l], "-", "o", DESCRIPTIONS.get(l, "")) for l in labels],
                 f"{OUT}/{name}_legend.png")


def training_chart(run_dir):
    with open(f"{run_dir}/training_log.csv") as f:
        rows = [[float(v) for v in r] for r in list(csv.reader(f))[1:]]
    run = os.path.basename(run_dir)
    columns = list(zip(*rows))
    for who, r_col, b_col, color in [("defender", 1, 2, "#377eb8"), ("attacker", 3, 4, "#e41a1c")]:
        if columns[r_col][0] != columns[r_col][0]:   # nan: defender-only run
            continue
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        ax.plot(*moving_average(columns[r_col]), color=color)
        ax.set_title(f"{who} training, {run}\n(20-episode average)")
        ax.set_xlabel("episode")
        ax.set_ylabel("reward")
        ax_b = ax.twinx()
        ax_b.plot(*moving_average(columns[b_col]), color="#999999", linestyle="--")
        ax_b.set_ylabel("sensitive hosts breached at end")
        fig.tight_layout()
        fig.savefig(f"{OUT}/training_{run}_{who}.png", dpi=150)
        plt.close(fig)


def find_legend_boxes(rgb):
    """Bounding boxes of matplotlib legend frames: a hollow rounded rectangle
    drawn in light grey (214: 0.8 grey at 0.8 opacity on white)."""
    grey = np.all((rgb >= 210) & (rgb <= 218), axis=2)
    todo = set(zip(*np.nonzero(grey)))
    boxes = []
    while todo:
        stack, pixels = [todo.pop()], []
        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if (y + dy, x + dx) in todo:
                        todo.remove((y + dy, x + dx))
                        stack.append((y + dy, x + dx))
        ys, xs = np.array(pixels).T
        top, bottom, left, right = ys.min(), ys.max(), xs.min(), xs.max()
        if right - left < 100 or bottom - top < 50:
            continue
        # a frame: both side edges and both top/bottom edges are mostly present
        sides = [len(set(ys[xs <= left + 2])) / (bottom - top),
                 len(set(ys[xs >= right - 2])) / (bottom - top),
                 len(set(xs[ys <= top + 2])) / (right - left),
                 len(set(xs[ys >= bottom - 2])) / (right - left)]
        if min(sides) > 0.8:
            boxes.append((top, bottom, left, right))
    return boxes


def strip_legends(name, expected):
    source, target = f"charts/{name}.png", f"{OUT}/{name}.png"
    if not os.path.exists(source):
        print(f"skipped {name}: no {source}")
        return
    if expected == 0:
        shutil.copy(source, target)
        return
    rgb = np.array(Image.open(source).convert("RGB"))
    boxes = find_legend_boxes(rgb)
    if len(boxes) != expected:
        print(f"skipped {name}: expected {expected} legend boxes, found {len(boxes)}")
        return
    for top, bottom, left, right in boxes:
        rgb[top - 1:bottom + 2, left - 1:right + 2] = 255
    Image.fromarray(rgb).save(target)
    print(f"{name}: removed {len(boxes)} legend(s)")


def shared_legends():
    def lines(entries):
        return [(name, color, "-", "", text) for name, color, text in entries]

    legend_table(lines([("none", "#ca0020", NONE), ("sweep", "#f4a582", SWEEP),
                        ("untrained", "#bababa", UNTRAINED),
                        ("trained", "#404040", "Trained on 12/16/24 hosts, 1,000 episodes")]),
                 f"{OUT}/legend_defenders.png")
    legend_table(lines([("random", "#f4a582", "Picks a random host and action"),
                        ("greedy", "#ca0020", "Scripted: most valuable host first, tries each action once"),
                        ("untrained", "#bababa", UNTRAINED)]),
                 f"{OUT}/legend_attackers.png")
    legend_table(lines([("No defense", "#cc4444", NONE),
                        ("Random defender", "#888888", "Picks a random host and action"),
                        ("Sweep defender", "#4488cc", SWEEP)]),
                 f"{OUT}/legend_baselines.png")
    for who, color in [("defender", "#377eb8"), ("attacker", "#e41a1c")]:
        legend_table([("reward", color, "-", "", f"The {who}'s total reward per episode"),
                      ("breached", "#999999", "--", "", "Sensitive hosts breached at the end")],
                     f"{OUT}/legend_training_{who}.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for log, (name, attacker) in SIZE_LOGS.items():
        table = f"{OUT}/{name}.csv"
        if os.path.exists(log):
            sizes, tables = read_log(log)
            write_table(table, sizes, tables)
        elif os.path.exists(table):
            sizes, tables = read_table(table)
        else:
            print(f"skipped {name}: no {log} and no {table}")
            continue
        size_chart(name, attacker, sizes, tables)
        print(f"{name}: {', '.join(tables['score'])}")
    for run_dir in sorted(glob.glob("runs/*")):
        if re.search(r"\d+ep", run_dir) and os.path.exists(f"{run_dir}/training_log.csv"):
            training_chart(run_dir.replace("\\", "/"))
    for name, expected in STRIP.items():
        strip_legends(name, expected)
    shared_legends()
