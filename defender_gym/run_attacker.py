"""Isolated test of the attacker policies (Planned Work: "run isolated tests").

Plays each attacker policy for N episodes against a fixed defender, on the
small and the medium scenario, prints the average results, and saves a
chart to charts/attacker_vs_<defender>_<MM>_<DD>.png.

Usage (from inside defender_gym/, with the venv active):
    python run_attacker.py ../NASimEmu-master/scenarios [episodes] [none|sweep|random] [runs/<run folder>]

The last argument picks the fixed defender (default none). Run it once with
none (the attacker's raw strength) and once with sweep (against a defense).

What a healthy result looks like:
    - greedy clearly beats random (it actually plans its attacks)
    - untrained (learned network, random weights) scores about the same as random
    - untrained never picks a padded (non-existent) host row
    - greedy does not collapse on medium compared to small

"success %" is the share of episodes where the attacker breached at least one
sensitive host. Against NoDefense it equals 100 minus the defender win rate
used in the proposal, so this run doubles as the proposal's NoOp baseline.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")  # save to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np

from env import latest_run, AttackerEnv, chart_path, scenario_path
from policies import GreedyAttacker, NoDefense, RandomAttacker, RandomDefender, SweepDefender

# The learned policy needs torch. If torch isn't installed, skip it
# instead of crashing, so the scripted attackers can still be tested.
try:
    from policies.learned import LearnedPolicy
except ImportError:
    LearnedPolicy = None

# Generated topologies (presets defined in env.py): small = training distribution,
# medium = held-out test distribution. To go back to the fixed files, put
# "sm_entry_dmz_two_subnets" / "md_entry_dmz_two_subnets" here.
SCENARIOS = {
    "small": "train-gen",   # generated each reset, ~8 hosts (see env.py)
    "medium": "test-gen",   # held out: generated, ~16 hosts, deeper subnet tree
}


def run_episodes(env, policy, episodes):
    """Play `episodes` full games with `policy` as the attacker.

    Returns:
      totals   - total attacker reward per episode
      breached - sensitive hosts compromised at the end of each episode
      padded   - how many times the policy picked a padded host row, per episode
      curve    - mean exposure at each time unit, averaged over all episodes
    """
    totals, breached, padded, curves = [], [], [], []
    for _ in range(episodes):
        obs = env.reset()
        # AttackerEnv.reset() does NOT reset the attacker policy we pass in,
        # so we do it here. GreedyAttacker needs the action list to know
        # which actions exist, and it clears its "already tried" memory.
        policy.reset({"action_list": env.sim.action_list})

        done, total, bad_picks = False, 0.0, 0
        while not done:
            mask = env.host_mask()  # True for real hosts, False for padding
            action = policy.act(obs, mask)
            # action = [host row, action kind]. A row past the real hosts
            # is padding: the env turns it into a NoOp, but a working
            # policy should never choose it.
            if not mask[int(action[0])]:
                bad_picks += 1
            obs, r, done, info = env.step(action)
            total += r

        # Exposure at t = 1, 2, ... (0 = nothing taken, 1 = all sensitive hosts rooted)
        curve = env.curve("exposure")
        totals.append(total)
        breached.append(info["breached"])
        padded.append(bad_picks)
        curves.append(curve)
    return (np.array(totals), np.array(breached), np.array(padded),
            np.array(curves).mean(axis=0))


def make_attackers(env):
    """Build the attackers to test. A new set is made per scenario."""
    attackers = {"random": RandomAttacker(), "greedy": GreedyAttacker()}
    if LearnedPolicy is not None:
        # Untrained network, sized from the env's observation/action shapes.
        attackers["untrained"] = LearnedPolicy.for_env(env)
        # Trained network from trainer.py, if it has been run.
        # (defender-only training runs have no attacker.pt)
        if RUN_DIR is not None and os.path.exists(f"{RUN_DIR}/attacker.pt"):
            attackers["trained"] = LearnedPolicy.from_file(f"{RUN_DIR}/attacker.pt")
    return attackers


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "scenarios"
    episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    # Optional 4th argument: which training run to test as "trained"
    # (a folder in runs/). Default: the newest run.
    RUN_DIR = sys.argv[4] if len(sys.argv) > 4 else latest_run()
    print("trained attacker:", f"{RUN_DIR}/attacker.pt" if RUN_DIR else "none (no runs/ yet)")
    defender_name = sys.argv[3] if len(sys.argv) > 3 else "none"
    DEFENDERS = {"none": NoDefense, "sweep": SweepDefender, "random": RandomDefender}

    if LearnedPolicy is None:
        print("torch not installed: skipping the learned policy\n")

    # results[size][label] = (totals, breached, padded, curve), used for the chart
    results = {}
    for size, name in SCENARIOS.items():
        # none = the defender never acts, so we measure the attacker's
        # strength on its own. sweep / random = a fixed scripted defender.
        env = AttackerEnv(scenario_path(folder, name), defender=DEFENDERS[defender_name]())

        print(f"=== {size} ({name}) vs {defender_name} defender, "
              f"{episodes} episodes x {env.game.max_time:g} time units")
        # success = % of episodes where the attacker compromised at least one
        # sensitive host. Against NoDefense this is 100 - the defender win rate
        # from the proposal's metrics.
        print(f"{'attacker':<10} {'reward (mean +- std)':>22} {'breached':>10} "
              f"{'success %':>10} {'padded picks':>13}")
        results[size] = {}
        for label, policy in make_attackers(env).items():
            totals, breached, padded, curve = run_episodes(env, policy, episodes)
            results[size][label] = (totals, breached, padded, curve)
            print(f"{label:<10} {totals.mean():>13.2f} +- {totals.std():<6.2f}"
                  f"{breached.mean():>10.2f} {100 * (breached > 0).mean():>10.0f} "
                  f"{padded.sum():>13d}")
        print()

    # Chart: one row per scenario size, three panels per row.
    #   left   - exposure over the episode (how fast each attacker gets in)
    #   middle - sensitive hosts breached at the end (higher = stronger attacker)
    #   right  - total attacker reward
    # ColorBrewer RdGy (4-class), the slide palette
    colors = {"greedy": "#ca0020", "random": "#f4a582", "untrained": "#bababa", "trained": "#404040"}
    fig, axes = plt.subplots(len(results), 3, figsize=(16, 4.5 * len(results)), squeeze=False)
    for (size, by_attacker), (ax1, ax2, ax3) in zip(results.items(), axes):
        labels = list(by_attacker)
        bar_colors = [colors[l] for l in labels]

        for label, (_, _, _, curve) in by_attacker.items():
            ax1.plot(curve, label=label, color=colors[label])
        ax1.set_title(f"{size}: exposure over time (mean)")
        ax1.set_xlabel("time")
        ax1.set_ylabel("exposure (0 to 1)")
        ax1.set_ylim(0, 1)
        ax1.legend()

        # Bars show the mean, error bars show one standard deviation.
        breached = [by_attacker[l][1] for l in labels]
        ax2.bar(labels, [b.mean() for b in breached], yerr=[b.std() for b in breached],
                capsize=6, color=bar_colors)
        ax2.set_title(f"{size}: sensitive hosts breached at end")
        ax2.set_ylabel("hosts")

        totals = [by_attacker[l][0] for l in labels]
        ax3.bar(labels, [t.mean() for t in totals], yerr=[t.std() for t in totals],
                capsize=6, color=bar_colors)
        ax3.set_title(f"{size}: total attacker reward")
        ax3.set_ylabel("reward")

    fig.suptitle(f"Attacker policies vs {defender_name} defender, {episodes} episodes each")
    fig.tight_layout()
    out = chart_path(f"attacker_vs_{defender_name}")
    fig.savefig(out, dpi=150)
    print(f"Saved chart to {out}")

    # Slide chart: small only, exposure and breaches.
    by_attacker = results["small"]
    labels = list(by_attacker)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    for label, (_, _, _, curve) in by_attacker.items():
        ax1.plot(curve, label=label, color=colors[label])
    ax1.set_title(f"small: exposure over time (mean, {episodes} episodes)")
    ax1.set_xlabel("time")
    ax1.set_ylabel("exposure (0 to 1)")
    ax1.set_ylim(0, 1)
    ax1.legend()
    breached = [by_attacker[l][1] for l in labels]
    ax2.bar(labels, [b.mean() for b in breached], yerr=[b.std() for b in breached],
            capsize=6, color=[colors[l] for l in labels])
    ax2.set_title("small: sensitive hosts breached at end")
    ax2.set_ylabel("hosts")
    fig.suptitle(f"Attacker policies vs {defender_name} defender, small network ({episodes} episodes)")
    fig.tight_layout()
    out = chart_path(f"attacker_vs_{defender_name}_small")
    fig.savefig(out, dpi=150)
    print(f"Saved chart to {out}")
