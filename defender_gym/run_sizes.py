"""Size-invariance test: how does a defender do as the network grows or shrinks?

Plays none, sweep, an untrained network and each trained run you name on
generated networks of every size in SIZES (4 to 32 hosts), against a fixed
attacker. A defender that is size invariant keeps the same quality at every size,
including sizes it never trained on.

Because raw reward depends on the network, the main number is the normalized
score: (reward - none) / (sweep - none) on the same size. 0 = no better than
doing nothing, 1 = as good as the Sweep defender. Win % and false restores are
printed alongside. Saves charts/sizes_<attacker>_<MM>_<DD>.png.

Usage (from inside defender_gym/, with the venv active):
    python run_sizes.py [episodes] [greedy|random] [label=runs/<run folder> ...]

Example:
    python run_sizes.py 50 greedy small=runs/12_01_small_2000ep mixed=runs/12_02_mixed
"""
import sys

import matplotlib
matplotlib.use("Agg")  # save to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np

from env import DefenderEnv, SIZES, chart_path
from policies import GreedyAttacker, NoDefense, RandomAttacker, SweepDefender
from policies.learned import LearnedPolicy
from run_defender import run_episodes

ATTACKERS = {"greedy": GreedyAttacker, "random": RandomAttacker}

if __name__ == "__main__":
    episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    attacker_name = sys.argv[2] if len(sys.argv) > 2 else "greedy"
    runs = dict(a.split("=", 1) for a in sys.argv[3:])  # label -> run folder

    # results[label][size] = dict from run_episodes
    results = {}
    for size in SIZES:
        env = DefenderEnv(f"gen-{size}", attacker=ATTACKERS[attacker_name]())
        defenders = {"none": NoDefense(), "sweep": SweepDefender(),
                     "untrained": LearnedPolicy.for_env(env)}
        for label, run_dir in runs.items():
            defenders[label] = LearnedPolicy.from_file(f"{run_dir}/defender.pt")
        for label, policy in defenders.items():
            results.setdefault(label, {})[size] = run_episodes(env, policy, episodes)
        print(f"size {size} done", flush=True)

    def mean_reward(label, size):
        return results[label][size]["totals"].mean()

    def score(label, size):
        none, sweep = mean_reward("none", size), mean_reward("sweep", size)
        return (mean_reward(label, size) - none) / (sweep - none)

    labels = list(results)
    print(f"\nvs {attacker_name} attacker, {episodes} episodes per size")
    for title, fn in [("normalized score (0 = none, 1 = sweep)", lambda l, s: f"{score(l, s):>7.2f}"),
                      ("win % (no sensitive host breached)",
                       lambda l, s: f"{100 * (results[l][s]['breached'] == 0).mean():>7.0f}"),
                      ("false restores per episode",
                       lambda l, s: f"{results[l][s]['false_r'].mean():>7.1f}")]:
        print(f"\n{title}")
        print(f"{'hosts':<10}" + "".join(f"{s:>7d}" for s in SIZES))
        for label in labels:
            print(f"{label:<10}" + "".join(fn(label, s) for s in SIZES))

    colors = {"none": "#ca0020", "sweep": "#f4a582", "untrained": "#bababa"}
    trained_colors = ["#404040", "#0571b0", "#92c5de", "#7b3294"]
    for i, label in enumerate(runs):
        colors[label] = trained_colors[i % len(trained_colors)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    for label in labels:
        ax1.plot(SIZES, [score(label, s) for s in SIZES], marker="o", label=label, color=colors[label])
        ax2.plot(SIZES, [100 * (results[label][s]["breached"] == 0).mean() for s in SIZES],
                 marker="o", label=label, color=colors[label])
    ax1.set_title("normalized score by network size (0 = none, 1 = sweep)")
    ax1.set_ylabel("score")
    ax2.set_title("win % by network size")
    ax2.set_ylabel("win %")
    for ax in (ax1, ax2):
        ax.set_xlabel("hosts")
        ax.set_xscale("log", base=2)
        ax.set_xticks(SIZES)
        ax.set_xticklabels(SIZES)
        ax.legend()
    fig.suptitle(f"Defenders vs {attacker_name} attacker across network sizes ({episodes} episodes each)")
    fig.tight_layout()
    out = chart_path(f"sizes_{attacker_name}")
    fig.savefig(out, dpi=150)
    print(f"\nSaved chart to {out}")
