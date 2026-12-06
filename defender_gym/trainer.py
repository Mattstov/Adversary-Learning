"""Train the attacker and the defender with PPO.

Both agents are LearnedPolicy networks (policies/learned.py). Two modes:

    separate   (default) each agent trains against a fixed scripted opponent:
               defender vs DEFENDER_OPPONENT (greedy) in DefenderEnv,
               attacker vs ATTACKER_OPPONENT (no defense) in AttackerEnv.
               Each episode, each agent plays one game of its own.
    selfplay   the two learned agents play each other in DefenderEnv on the
               shared game clock. Both keep learning.

The game runs in simulated real time (see env.py): actions take time, and an
agent decides again only when its last action has finished. PPO discounts by
GAMMA ** (time elapsed), so slow actions are not unfairly cheap.

Every UPDATE_EVERY episodes, each agent gets one PPO update from its own steps.

Usage (from inside defender_gym/, with the venv active):
    python trainer.py ../NASimEmu-master/scenarios [episodes] [small|medium|mixed|large] [separate|selfplay|defender]

small = 8 hosts, medium = 16, mixed = a random one of 4/6/8/12 hosts per game,
large = a random one of 12/16/24 (for size invariance; test with run_sizes.py).
defender = train only the defender (vs DEFENDER_OPPONENT), no attacker: half the time.

Defaults: 1000 episodes, small, separate. Every run gets its own folder,
runs/<MM>_<DD>_<size>_<episodes>ep[_selfplay][_2, _3, ...], holding:
    defender.pt, attacker.pt               final policies
    defender_ep<N>.pt, attacker_ep<N>.pt   a copy every SAVE_EVERY episodes
    training_log.csv                       one row per episode
    training_curves.png                    rewards and breaches over training
    config.txt                             the settings this run used
The curves are also saved to charts/training_curves_<MM>_<DD>.png.

To see what each agent learned, test them with run_defender.py and
run_attacker.py. They use the newest run folder by default (or one you name)
and add a "trained" bar for it.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")  # save to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
import torch

from env import AttackerEnv, DefenderEnv, chart_path, new_run_dir, scenario_path
from policies import GreedyAttacker, NoDefense, RandomAttacker, RandomDefender, SweepDefender
from policies.learned import LearnedPolicy

SCENARIOS = {
    "small": "train-gen",   # generated each reset, ~8 hosts (see env.py)
    "medium": "test-gen",   # held out: generated, ~16 hosts, deeper subnet tree
    # Every game is a random one of these sizes (4, 6, 8 or 12 hosts). 16, 24 and
    # 32 are never trained on, so run_sizes.py can test generalising to larger networks.
    "mixed": "gen-4:gen-6:gen-8:gen-12",
    # Larger base: 12, 16 or 24 hosts per game. Smaller sizes (4-8) and 32 are
    # never trained on: does a larger base generalise down, and up?
    "large": "gen-12:gen-16:gen-24",
}
# Fixed scripted opponents for "separate" mode. Swap in RandomAttacker,
# RandomDefender or SweepDefender (all imported above) to train against another.
DEFENDER_OPPONENT = GreedyAttacker   # the attacker the defender trains against
ATTACKER_OPPONENT = NoDefense        # the defender the attacker trains against

UPDATE_EVERY = 10   # episodes between PPO updates (about 10 x 30-100 decisions per update)
SAVE_EVERY = 100    # episodes between checkpoint copies
SEED = 0

# PPO settings (standard defaults)
LR = 3e-4           # learning rate
GAMMA = 0.99        # discount: how much future reward counts
LAM = 0.95          # GAE smoothing for the advantages
CLIP = 0.2          # how far one update may move the policy
EPOCHS = 4          # passes over the collected steps per update
MINIBATCH = 256     # steps per gradient step
VALUE_COEF = 0.5    # weight of the critic's loss
ENTROPY_COEF = 0.01 # bonus for keeping some randomness, so it keeps exploring
MAX_GRAD = 0.5      # gradient clipping


class Agent:
    """One learning agent: its policy, its optimizer, and the steps it has
    collected since its last update."""

    def __init__(self, policy):
        self.policy = policy
        self.opt = torch.optim.Adam(policy.net.parameters(), lr=LR)
        self.clear()

    def clear(self):
        self.obs, self.mask, self.actions = [], [], []
        self.logp, self.values, self.rewards, self.dones, self.dts = [], [], [], [], []

    @torch.no_grad()
    def act(self, obs, mask):
        """Sample an action and remember what PPO needs about it."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32)[None]
        mask_t = torch.as_tensor(mask, dtype=torch.bool)[None]
        dist, value = self.policy.distribution(obs_t, mask_t)
        sampled = dist.sample()        # (1, 2): host row, action kind
        action = sampled[0].numpy()

        self.obs.append(np.array(obs, dtype=np.float32))
        self.mask.append(np.array(mask, dtype=bool))
        self.actions.append(action)
        self.logp.append(float(dist.log_prob(sampled)))
        self.values.append(float(value))
        return action

    def record(self, reward, done, dt=1.0):
        """`dt` is the game time this action took to resolve (info["dt"]).
        Actions take different amounts of time, so the discount is per unit of
        time: GAMMA ** dt."""
        self.rewards.append(reward)
        self.dones.append(done)
        self.dts.append(dt)

    def advantages(self):
        """GAE: how much better each action did than the critic expected.
        Returns (advantages, returns). Updates always happen at the end of an
        episode, so the last stored step is always done."""
        adv = np.zeros(len(self.rewards), dtype=np.float32)
        last = 0.0
        for t in reversed(range(len(self.rewards))):
            if self.dones[t]:
                next_value, last = 0.0, 0.0  # episode ended: nothing comes after
            else:
                next_value = self.values[t + 1]
            gamma = GAMMA ** self.dts[t]
            delta = self.rewards[t] + gamma * next_value - self.values[t]
            last = delta + gamma * LAM * last
            adv[t] = last
        return adv, adv + np.array(self.values, dtype=np.float32)

    def update(self):
        """One PPO update on everything collected since the last one."""
        adv, returns = self.advantages()
        obs = torch.as_tensor(np.array(self.obs))
        mask = torch.as_tensor(np.array(self.mask))
        actions = torch.as_tensor(np.array(self.actions))
        old_logp = torch.as_tensor(self.logp, dtype=torch.float32)
        returns = torch.as_tensor(returns)
        adv = torch.as_tensor(adv)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        for _ in range(EPOCHS):
            for idx in torch.randperm(len(adv)).split(MINIBATCH):
                logp, entropy, value = self.policy.evaluate(obs[idx], mask[idx], actions[idx])
                # Clipped PPO objective: push up good actions, but not too far at once.
                ratio = torch.exp(logp - old_logp[idx])
                policy_loss = -torch.min(ratio * adv[idx],
                                         ratio.clamp(1 - CLIP, 1 + CLIP) * adv[idx]).mean()
                value_loss = ((value - returns[idx]) ** 2).mean()
                loss = policy_loss + VALUE_COEF * value_loss - ENTROPY_COEF * entropy.mean()

                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.net.parameters(), MAX_GRAD)
                self.opt.step()
        self.clear()


def moving_average(x, n=20):
    """(episode numbers, n-episode average). The first average needs n episodes,
    so the curve starts at episode n, not 0."""
    x = np.asarray(x, dtype=float)
    if len(x) < n:
        return np.arange(1, len(x) + 1), x
    return np.arange(n, len(x) + 1), np.convolve(x, np.ones(n) / n, mode="valid")


def play_alone(env, agent):
    """One game with `agent` choosing every move; the env's scripted opponent
    moves inside env.step(). Returns (total reward, sensitive hosts breached)."""
    obs, done, total = env.reset(), False, 0.0
    while not done:
        action = agent.act(obs, env.host_mask())
        obs, r, done, info = env.step(action)
        agent.record(r, done, info["dt"])
        total += r
    return total, info["breached"]


def play_each_other(env, defender, attacker):
    """One game between the two learned agents on the shared clock. Each agent
    decides only when its previous action has finished, so their decisions
    interleave unevenly (a slow Restore leaves the attacker acting several
    times). An agent's reward for a decision is everything earned from the
    moment it acted until it is free again. Returns (defender reward,
    attacker reward, sensitive hosts breached)."""
    env.new_game()  # fresh network, nothing compromised
    agents = {"def": defender, "att": attacker}
    totals = {"def": 0.0, "att": 0.0}
    waiting = set()   # sides that acted and have not been given their reward yet
    while True:
        for side in ("def", "att"):
            if side in waiting and (env.is_idle(side) or env.done):
                r, dt = env.collect(side)
                agents[side].record(r, env.done, dt)
                totals[side] += r
                waiting.discard(side)
        if env.done:
            break
        for side in ("def", "att"):
            if env.is_idle(side):
                if side == "def":
                    action = defender.act(env._obs(), env.host_mask())
                else:
                    att_obs, att_mask = env.attacker_view()
                    action = attacker.act(att_obs, att_mask)
                env.issue(side, action)
                waiting.add(side)
        env.advance()
    return totals["def"], totals["att"], len(env._sensitive_compromised())


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "scenarios"
    episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    size = sys.argv[3] if len(sys.argv) > 3 else "small"
    mode = sys.argv[4] if len(sys.argv) > 4 else "separate"
    assert mode in ("separate", "selfplay", "defender"), "mode must be separate, selfplay or defender"

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    run_dir = new_run_dir(f"{size}_{episodes}ep" + {"selfplay": "_selfplay", "defender": "_defonly"}.get(mode, ""))
    print(f"Saving this run to {run_dir}/")

    path = scenario_path(folder, SCENARIOS[size])
    attacker = None
    if mode in ("separate", "defender"):
        def_env = DefenderEnv(path, attacker=DEFENDER_OPPONENT())  # resets the attacker each game
        defender = Agent(LearnedPolicy.for_env(def_env))
        opponents = f"defender vs {DEFENDER_OPPONENT.__name__}"
        if mode == "separate":
            att_env = AttackerEnv(path, defender=ATTACKER_OPPONENT())  # resets the defender each game
            attacker = Agent(LearnedPolicy.for_env(att_env))
            opponents += f", attacker vs {ATTACKER_OPPONENT.__name__}"
    else:
        # We call env.play() with both agents' actions, so the scripted
        # attacker stub inside DefenderEnv is never used.
        env = DefenderEnv(path)
        att_obs, _ = env.attacker_view()
        defender = Agent(LearnedPolicy.for_env(env))  # 4 features per host, 3 action kinds
        attacker = Agent(LearnedPolicy(att_obs.shape[1], len(env.sim.action_list)))
        opponents = "defender vs learned attacker (self-play)"

    print(f"Training on {size} ({SCENARIOS[size]}), {episodes} episodes, mode {mode}, "
          f"PPO update every {UPDATE_EVERY} episodes")
    print(f"  {opponents}")
    print(f"{'episodes':>9} {'defender reward':>16} {'breached':>9} "
          f"{'attacker reward':>16} {'breached':>9}")

    # One row per episode: episode, defender reward, breached in the defender's
    # game, attacker reward, breached in the attacker's game. In selfplay both
    # agents share one game, so the two breach columns are the same. In
    # defender mode the attacker columns are nan.
    nan = float("nan")
    log = []
    for ep in range(1, episodes + 1):
        if mode == "separate":
            def_total, def_breached = play_alone(def_env, defender)
            att_total, att_breached = play_alone(att_env, attacker)
        elif mode == "defender":
            def_total, def_breached = play_alone(def_env, defender)
            att_total, att_breached = nan, nan
        else:
            def_total, att_total, def_breached = play_each_other(env, defender, attacker)
            att_breached = def_breached
        log.append((ep, def_total, def_breached, att_total, att_breached))

        if ep % UPDATE_EVERY == 0:
            defender.update()
            if attacker:
                attacker.update()
            recent = np.array(log[-UPDATE_EVERY:])
            print(f"{ep:>9} {recent[:, 1].mean():>16.2f} {recent[:, 2].mean():>9.2f} "
                  f"{recent[:, 3].mean():>16.2f} {recent[:, 4].mean():>9.2f}", flush=True)

        if ep % SAVE_EVERY == 0:
            defender.policy.save(f"{run_dir}/defender_ep{ep}.pt")
            if attacker:
                attacker.policy.save(f"{run_dir}/attacker_ep{ep}.pt")

    defender.policy.save(f"{run_dir}/defender.pt")
    print(f"Saved {run_dir}/defender.pt")
    if attacker:
        attacker.policy.save(f"{run_dir}/attacker.pt")
        print(f"Saved {run_dir}/attacker.pt")

    # What this run used, so runs (e.g. reward A vs B later) can't be mixed up.
    import datetime
    game_env = def_env if mode in ("separate", "defender") else env
    with open(f"{run_dir}/config.txt", "w") as f:
        f.write(f"date: {datetime.datetime.now():%Y-%m-%d %H:%M}\n"
                f"scenario: {size} ({SCENARIOS[size]})\n"
                f"episodes: {episodes}\nmode: {mode}\nopponents: {opponents}\n"
                f"seed: {SEED}\ndefender costs: {game_env.defender_costs}\n"
                f"max time: {game_env.max_time}\n"
                f"restore requires alert: {game_env.restore_requires_alert}\n"
                f"policy head: {'factored' if defender.policy.net.factored else 'joint'}\n"
                f"false restore cost: {game_env.false_restore_cost}\n"
                f"informed restore bonus: {game_env.informed_restore_bonus}\n"
                f"defender durations: {game_env.defender_durations}\n"
                f"attacker durations: { {c.__name__: d for c, d in game_env.attacker_durations.items()} }\n"
                f"lr {LR}, gamma {GAMMA}, lam {LAM}, clip {CLIP}, epochs {EPOCHS}, "
                f"minibatch {MINIBATCH}, entropy {ENTROPY_COEF}, update every {UPDATE_EVERY} eps\n")

    with open(f"{run_dir}/training_log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "defender_reward", "defender_game_breached",
                         "attacker_reward", "attacker_game_breached"])
        writer.writerows(log)
    print(f"Saved {run_dir}/training_log.csv and config.txt")

    # Chart: one panel per agent, 20-episode moving average. Reward on the left
    # axis, breaches (dashed) on the right. A defender that is learning: reward
    # rises, breaches fall. An attacker that is learning: both rise.
    log = np.array(log)
    def_opp = DEFENDER_OPPONENT.__name__ if mode != "selfplay" else "learned attacker"
    att_opp = ATTACKER_OPPONENT.__name__ if mode == "separate" else "learned defender"
    panels = [("defender", def_opp, 1, 2, "#377eb8"), ("attacker", att_opp, 3, 4, "#e41a1c")]
    if mode == "defender":
        panels = panels[:1]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.5), squeeze=False)
    # ColorBrewer Set1
    for ax, (name, opp, r_col, b_col, color) in zip(axes[0], panels):
        ax.plot(*moving_average(log[:, r_col]), color=color, label="reward")
        ax.set_title(f"{name} vs {opp} (20-episode average)")
        ax.set_xlabel("episode")
        ax.set_ylabel("reward")
        ax_b = ax.twinx()
        ax_b.plot(*moving_average(log[:, b_col]), color="#999999", linestyle="--", label="breached")
        ax_b.set_ylabel("sensitive hosts breached at end")
        ax.legend(loc="upper left")
        ax_b.legend(loc="upper right")
    fig.suptitle(f"Training on {size}, {episodes} episodes, {mode}")
    fig.tight_layout()
    fig.savefig(f"{run_dir}/training_curves.png", dpi=150)
    out = chart_path("training_curves")
    fig.savefig(out, dpi=150)
    print(f"Saved chart to {run_dir}/training_curves.png and {out}")
