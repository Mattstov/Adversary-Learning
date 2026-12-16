"""The two slide charts, each as its own image, for one trained run:

    breached_bar_<size>_<MM>_<DD>.png    sensitive hosts breached at the end
    exposure_over_time_<size>_<MM>_<DD>.png   mean exposure at each time unit

Defenders: none, sweep, untrained, trained (same colours as the earlier slides),
vs a fixed attacker, on the small (train-gen) and medium (test-gen) networks.
Saved to charts/.

Usage (from inside defender_gym/, with the venv active):
    python slide_charts.py [episodes] [greedy|random] [runs/<run folder>]

Defaults: 100 episodes, greedy, the newest run.
"""
import sys

import matplotlib
matplotlib.use("Agg")  # save to a file, no window needed
import matplotlib.pyplot as plt

import run_defender
from env import DefenderEnv, chart_path, latest_run
from policies import GreedyAttacker, RandomAttacker
from run_defender import SCENARIOS, make_defenders, run_episodes

ATTACKERS = {"greedy": GreedyAttacker, "random": RandomAttacker}
# ColorBrewer RdGy (4-class), the slide palette
COLORS = {"none": "#ca0020", "sweep": "#f4a582", "untrained": "#bababa", "trained": "#404040"}

if __name__ == "__main__":
    episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    attacker_name = sys.argv[2] if len(sys.argv) > 2 else "greedy"
    run_defender.RUN_DIR = sys.argv[3] if len(sys.argv) > 3 else latest_run()  # used by make_defenders
    print("trained defender:", f"{run_defender.RUN_DIR}/defender.pt")

    for size, name in SCENARIOS.items():
        env = DefenderEnv(name, attacker=ATTACKERS[attacker_name]())
        res = {}
        for label, policy in make_defenders(env).items():
            res[label] = run_episodes(env, policy, episodes)
            b = res[label]["breached"]
            print(f"{size:<7}{label:<10} breached {b.mean():.2f} +- {b.std():.2f}", flush=True)

        # 1. breached bar: mean, error bars = one standard deviation
        fig, ax = plt.subplots(figsize=(6, 4.5))
        data = [r["breached"] for r in res.values()]
        ax.bar(list(res), [d.mean() for d in data], yerr=[d.std() for d in data],
               capsize=6, color=[COLORS[l] for l in res])
        ax.set_title(f"{size}: sensitive hosts breached at end "
                     f"({episodes} episodes, vs {attacker_name})")
        ax.set_ylabel("hosts")
        fig.tight_layout()
        out = chart_path(f"breached_bar_{size}")
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print("Saved", out)

        # 2. exposure over time: mean over episodes (0 = nothing taken, 1 = all sensitive hosts rooted)
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for label, r in res.items():
            ax.plot(range(1, len(r["curve"]) + 1), r["curve"], label=label, color=COLORS[label])
        ax.set_title(f"{size}: exposure over time (mean, {episodes} episodes, vs {attacker_name})")
        ax.set_xlabel("time")
        ax.set_ylabel("exposure (0 to 1)")
        ax.set_ylim(0, 1)
        ax.legend()
        fig.tight_layout()
        out = chart_path(f"exposure_over_time_{size}")
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print("Saved", out)
