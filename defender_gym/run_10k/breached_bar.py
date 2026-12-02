"""Bar chart of sensitive hosts breached at end, small scenario vs greedy attacker,
for the defenders none / sweep / untrained / trained (checkpoints/defender.pt here).

Run from inside run_10k/ with PYTHONPATH=..:
    python breached_bar.py ../../NASimEmu-master/scenarios [episodes]
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env import DefenderEnv
from policies import GreedyAttacker
from policies.learned import LearnedPolicy
from run_defender import make_defenders, run_episodes, SCENARIOS

folder = sys.argv[1]
episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 100

env = DefenderEnv(f"{folder}/{SCENARIOS['small']}.v2.yaml", attacker=GreedyAttacker())
colors = {"none": "#ca0020", "sweep": "#f4a582", "untrained": "#bababa", "trained": "#404040"}
res = {}
for label, policy in make_defenders(env).items():  # picks up ./checkpoints/defender.pt
    res[label] = run_episodes(env, policy, episodes)["breached"]
    print(f"{label:<10} breached {res[label].mean():.2f} +- {res[label].std():.2f}")

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.bar(list(res), [d.mean() for d in res.values()], yerr=[d.std() for d in res.values()],
       capsize=6, color=[colors[l] for l in res])
ax.set_title(f"small: sensitive hosts breached at end ({episodes} episodes, vs greedy)")
ax.set_ylabel("hosts")
fig.tight_layout()
fig.savefig("breached_bar.png", dpi=150)
print("Saved breached_bar.png")
