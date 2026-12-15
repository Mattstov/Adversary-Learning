"""The final comparison: raw breach vs eased-in cost vs strict cost.

Tests every seed of each approach, plus the none and sweep baselines, against the
greedy attacker on every size, with the alert rule off (as in training). Sizes
4-12 were never trained on; 16-32 were, and are shown for reference.

Usage (from inside defender_gym/, with the venv active):
    python run_compare.py [episodes]          (default 500 per defender and size)

Saves:
    compare_results.csv                       one row per size, approach and seed
    charts/compare_approaches_<MM>_<DD>.png   win rate, exposure, false restores by size
    charts/compare_training_<MM>_<DD>.png     win rate during training
"""
import csv
import glob
import sys
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")  # save to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
import torch

from env import DefenderEnv, chart_path
from policies import GreedyAttacker, RandomAttacker, NoDefense, SweepDefender
from policies.learned import LearnedPolicy
from run_defender import run_episodes

UNSEEN, TRAINED = (4, 6, 8, 12), (16, 24, 32)
SIZES = UNSEEN + TRAINED
SEEDS = (1, 2, 3, 4, 5)
# label -> the part of the run folder's name that identifies the approach
ARMS = {"raw breach": "cost0", "cost eased in": "wrong0.3_ramp", "strict cost": "wrong0.3"}
STYLE = {"none": dict(color="#ca0020", linestyle=":"), "sweep": dict(color="#f4a582", linestyle="--"),
         "raw breach": dict(color="#404040"), "cost eased in": dict(color="#0571b0"),
         "strict cost": dict(color="#92c5de")}


def run_dir(arm, seed):
    found = glob.glob(f"runs/*_xl_5000ep_defonly_{ARMS[arm]}_seed{seed}")
    assert len(found) == 1, f"expected one run for {arm} seed {seed}, found {found}"
    return found[0]


def test_size(job):
    """Every defender on one network size. Returns CSV rows."""
    size, episodes = job
    torch.set_num_threads(1)
    cases = [("none", "", NoDefense), ("sweep", "", SweepDefender)]
    for arm in ARMS:
        for seed in SEEDS:
            path = f"{run_dir(arm, seed)}/defender.pt"
            cases.append((arm, seed, lambda p=path: LearnedPolicy.from_file(p)))
    rows = []
    for label, seed, make in cases:
        np.random.seed(1000 + size)      # every defender starts from the same seed
        torch.manual_seed(1000 + size)
        env = DefenderEnv(f"gen-{size}", attacker=RandomAttacker(), restore_requires_alert=False)
        r = run_episodes(env, make(), episodes)
        rows.append(dict(size=size, approach=label, seed=seed,
                         win=100 * float((r["breached"] == 0).mean()),
                         breached=float(r["breached"].mean()), exposure=float(r["curve"].mean()),
                         restores=float(r["restores"].mean()), false_restores=float(r["false_r"].mean())))
    print(f"size {size} done", flush=True)
    return rows


if __name__ == "__main__":
    episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    with Pool(len(SIZES)) as pool:
        rows = [row for part in pool.map(test_size, [(s, episodes) for s in SIZES]) for row in part]
    with open("compare_results_random.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def values(label, size, key):
        """One value per seed (a single one for the scripted baselines)."""
        return np.array([r[key] for r in rows if r["approach"] == label and r["size"] == size])

    labels = list(STYLE)
    for key, title, fmt in [("win", "win % (no sensitive host breached)", "{:.0f}"),
                            ("exposure", "breach exposure (0 to 1, lower is better)", "{:.3f}"),
                            ("false_restores", "false restores per game", "{:.1f}")]:
        print(f"\n{title}: mean over seeds (lowest-highest seed)")
        print(f"{'hosts':<14}" + "".join(f"{s:>18}" for s in SIZES))
        for label in labels:
            cells = []
            for s in SIZES:
                v = values(label, s, key)
                spread = f" ({fmt.format(v.min())}-{fmt.format(v.max())})" if len(v) > 1 else ""
                cells.append(f"{fmt.format(v.mean()) + spread:>18}")
            print(f"{label:<14}" + "".join(cells))

    # Chart 1: by network size. Line = mean over seeds, band = lowest to highest seed.
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, key, title in zip(axes, ("win", "exposure", "false_restores"),
                              ("win % (higher is better)", "breach exposure (lower is better)",
                               "false restores per game (lower is better)")):
        for label in labels:
            seeds = [values(label, s, key) for s in SIZES]
            ax.plot(SIZES, [v.mean() for v in seeds], marker="o", label=label, **STYLE[label])
            ax.fill_between(SIZES, [v.min() for v in seeds], [v.max() for v in seeds],
                            color=STYLE[label]["color"], alpha=0.2, linewidth=0)
        ax.axvspan(14, 36, color="#000000", alpha=0.05)
        ax.text(0.97, 0.02, "shaded: trained sizes", transform=ax.transAxes, ha="right", fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("hosts")
        ax.set_xscale("log", base=2)
        ax.set_xticks(SIZES)
        ax.set_xticklabels(SIZES)
    axes[0].legend()
    fig.suptitle(f"Three training approaches vs greedy attacker ({len(SEEDS)} seeds, "
                 f"{episodes} games per seed and size; band = seed range)")
    fig.tight_layout()
    out = chart_path("compare_approaches_random")
    fig.savefig(out, dpi=150)
    print(f"\nSaved {out}")

    # Chart 2: learning. Win % over the previous 250 training games.
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for arm in ARMS:
        curves = []
        for seed in SEEDS:
            log = np.genfromtxt(f"{run_dir(arm, seed)}/training_log.csv", delimiter=",", skip_header=1)
            curves.append(100 * np.convolve(log[:, 2] == 0, np.ones(250) / 250, mode="valid"))
        curves = np.array(curves)
        x = np.arange(250, 250 + curves.shape[1])
        ax.plot(x, curves.mean(axis=0), label=arm, **STYLE[arm])
        ax.fill_between(x, curves.min(axis=0), curves.max(axis=0), color=STYLE[arm]["color"],
                        alpha=0.2, linewidth=0)
    ax.axvspan(1000, 3000, color="#0571b0", alpha=0.05)
    ax.text(2000, 2, "eased-in penalty rising", ha="center", fontsize=8)
    ax.set_title("Win % during training on 16, 24 and 32 hosts (3 seeds; band = seed range)")
    ax.set_xlabel("training game")
    ax.set_ylabel("win % (previous 250 games)")
    ax.set_ylim(0, 100)
    ax.legend()
    fig.tight_layout()
    out = chart_path("compare_training")
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")
