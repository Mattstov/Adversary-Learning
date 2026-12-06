"""Checks for the real-time game clock in env.py.

Usage (from inside defender_gym/, with the venv active):
    python test_realtime.py

1. Regression: with every action lasting 1 (TURN_BASED), the event-driven env
   must reproduce the original lockstep env exactly. The original play() is
   copied below as the reference.
2. Real-time: with the default durations, episodes last exactly max_time, step
   gaps (dt) add up to it, a Restore takes its full duration, and the
   self-play loop hands each agent consistent rewards.
"""
import numpy as np

from env import (DefenderEnv, AttackerEnv, MONITOR, NOOP, RESTORE, TURN_BASED,
                 DEFENDER_DURATIONS)
from nasimemu.nasim.envs.action import NoOp
from policies import GreedyAttacker, NoDefense, RandomAttacker, RandomDefender, SweepDefender

STEPS = 40


def reference_play(env, def_action, att_action):
    """The original lockstep DefenderEnv.play(), operating on env's state."""
    row, kind = int(def_action[0]), int(def_action[1])
    if row < len(env.hosts):
        host = env._host(env.hosts[row])
        if kind == MONITOR:
            env.alert[row] = float(host.compromised)
        elif kind == RESTORE:
            host.compromised = False
            host.access = 0
            env.alert[row] = 0.0
            env.restored[row] = 1.0
    att_row, att_kind = int(att_action[0]), int(att_action[1])
    if att_row < len(env.attacker_rows):
        env.attacker_obs, _, _, _ = env.sim.step((env.attacker_rows[att_row], att_kind))
    else:
        env.attacker_obs, _, _, _ = env.sim.step(NoOp())
    return env._exposure(), len(env._sensitive_compromised())


def make_env(seed, attacker):
    # NASimEmuEnv.__init__ reseeds numpy from entropy, so seed AFTER building it.
    env = DefenderEnv("train-gen", attacker=attacker, max_time=STEPS, **TURN_BASED)
    np.random.seed(seed)
    return env


def trajectory_new(seed, defender, attacker):
    env = make_env(seed, attacker)
    obs, done, out = env.reset(), False, []
    defender.reset()
    while not done:
        obs, _, done, info = env.step(defender.act(obs, env.host_mask()))
        out.append((round(info["exposure"], 6), info["breached"]))
    return out


def trajectory_reference(seed, defender, attacker):
    env = make_env(seed, attacker)
    obs, out = env.reset(), []
    defender.reset()
    for _ in range(STEPS):
        att_obs, att_mask = env.attacker_view()
        d = defender.act(obs, env.host_mask())
        a = env.attacker.act(att_obs, att_mask)
        exposure, breached = reference_play(env, d, a)
        obs = env._obs()
        out.append((round(exposure, 6), breached))
    return out


def test_turn_based_matches_original():
    pairs = [("sweep vs greedy", SweepDefender, GreedyAttacker),
             ("none vs greedy", NoDefense, GreedyAttacker),
             ("sweep vs random", SweepDefender, RandomAttacker)]
    for name, make_def, make_att in pairs:
        for seed in range(3):
            new = trajectory_new(seed, make_def(), make_att())
            ref = trajectory_reference(seed, make_def(), make_att())
            assert new == ref, f"{name} seed {seed} differs:\n{new}\n{ref}"
        print(f"1. turn-based == original lockstep: {name} OK")


def test_realtime_defender_env():
    np.random.seed(0)
    env = DefenderEnv("train-gen", attacker=GreedyAttacker())
    for ep in range(5):
        obs, done, total_dt, steps = env.reset(), False, 0.0, 0
        policy = RandomDefender()
        while not done:
            obs, r, done, info = env.step(policy.act(obs, env.host_mask()))
            assert env.observation_space.contains(obs)
            assert info["dt"] > 0
            total_dt += info["dt"]
            steps += 1
        assert abs(env.t - env.max_time) < 1e-6
        assert abs(total_dt - env.max_time) < 1e-6, total_dt
        assert len(env.curve()) == int(env.max_time)
    print(f"2a. defender env: episodes last max_time, dt sums to it (last: {steps} decisions)")

    # A Restore must take its full duration (unless the episode ends first).
    # (rule off: this is a blind Restore, which the default rule turns into a NoOp)
    env = DefenderEnv("train-gen", attacker=GreedyAttacker(), restore_requires_alert=False)
    env.reset()
    _, _, done, info = env.step(np.array([0, RESTORE]))
    assert info["dt"] >= DEFENDER_DURATIONS[RESTORE] - 1e-9 and not done
    # ...and a Monitor only one tick.
    _, _, _, info = env.step(np.array([0, MONITOR]))
    assert abs(info["dt"] - DEFENDER_DURATIONS[MONITOR]) < 1e-9
    print("2b. Restore takes", DEFENDER_DURATIONS[RESTORE], "time units, Monitor", DEFENDER_DURATIONS[MONITOR])


def test_false_restore_penalty():
    from env import FALSE_RESTORE_COST
    # (the "restore needs an alert" rule is off here: we are testing the penalties)
    env = DefenderEnv("train-gen", attacker=NoAttackStub(), restore_requires_alert=False)
    env.reset()
    # Nothing is compromised (the attacker never acts), so this Restore is false.
    _, r, _, info = env.step(np.array([0, RESTORE]))
    assert info["false_restores"] == 1
    assert r <= -FALSE_RESTORE_COST, r
    _, r2, _, info2 = env.step(np.array([0, MONITOR]))
    assert info2["false_restores"] == 1 and r2 > -FALSE_RESTORE_COST
    env.reset()
    assert env.false_restores == 0

    # Blind Restore on a compromised host (no alert seen): no bonus, no penalty.
    env.reset()
    env._host(env.hosts[0]).compromised = True
    _, r, _, info = env.step(np.array([0, RESTORE]))
    assert info["false_restores"] == 0 and info["informed_restores"] == 0
    assert r < 0, r

    # Monitor first (alert), then Restore: the informed bonus is paid.
    env.reset()
    env._host(env.hosts[0]).compromised = True
    env.step(np.array([0, MONITOR]))
    assert env.alert[0] == 1.0
    _, r, _, info = env.step(np.array([0, RESTORE]))
    assert info["informed_restores"] == 1 and info["false_restores"] == 0
    assert r > 0, r
    print("2f. false restore costs a little, informed restore earns a bonus, blind hit neither")


def test_restore_requires_alert():
    env = DefenderEnv("train-gen", attacker=NoAttackStub())   # rule on by default
    env.reset()
    # Never alerted: the Restore is not legal and acts as a NoOp (1 tick, no penalty).
    env._host(env.hosts[0]).compromised = True
    _, r, _, info = env.step(np.array([0, RESTORE]))
    assert abs(info["dt"] - DEFENDER_DURATIONS[NOOP]) < 1e-9
    assert env._host(env.hosts[0]).compromised, "illegal Restore must not restore"
    assert info["false_restores"] == 0 and info["informed_restores"] == 0
    # After a Monitor shows the alert, the Restore is legal and takes full time.
    env.step(np.array([0, MONITOR]))
    _, r, _, info = env.step(np.array([0, RESTORE]))
    assert abs(info["dt"] - DEFENDER_DURATIONS[RESTORE]) < 1e-9
    assert not env._host(env.hosts[0]).compromised
    assert info["informed_restores"] == 1 and info["false_restores"] == 0
    print("2g. Restore on a host that never alerted is a NoOp; after an alert it works")


def test_policy_heads():
    import torch
    from policies.learned import LearnedPolicy
    torch.manual_seed(0)
    B, N, F, K = 3, 5, 6, 3
    obs = torch.rand(B, N, F)
    obs[..., 2] = (torch.rand(B, N) > 0.6).float()      # some hosts alerted
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
    for factored in (True, False):
        policy = LearnedPolicy(F, K, factored=factored, gate=(RESTORE, 2))
        dist, _ = policy.distribution(obs, mask)
        # Probabilities of every legal (host, kind) pair sum to 1; illegal ones are 0.
        total = torch.zeros(B)
        for h in range(N):
            for k in range(K):
                p = dist.log_prob(torch.tensor([[h, k]] * B)).exp()
                legal = mask[:, h] & ((k != RESTORE) | (obs[:, h, 2] > 0))
                assert torch.all(p[~legal] < 1e-6), "illegal action has probability"
                total += p
        assert torch.allclose(total, torch.ones(B), atol=1e-4), total
        assert torch.isfinite(dist.entropy()).all()
        for _ in range(200):
            a = dist.sample()
            for b in range(B):
                h, k = int(a[b, 0]), int(a[b, 1])
                assert mask[b, h], "sampled a padded host"
                assert k != RESTORE or obs[b, h, 2] > 0, "sampled an illegal Restore"
    print("2h. both heads: probabilities sum to 1, illegal and padded actions never sampled")

    # Checkpoints from before the factored head must still load and run.
    import os
    old = "runs/12_01_small_2000ep/defender.pt"
    if os.path.exists(old):
        p = LearnedPolicy.from_file(old)
        assert not p.net.factored
        a = p.act(np.random.rand(50, F).astype(np.float32), np.arange(50) < 8)
        assert a.shape == (2,)
        print("2i. an old joint-head checkpoint still loads and acts")


class NoAttackStub(RandomAttacker):
    """An attacker that only ever picks a padded row, i.e. waits."""
    def act(self, obs, mask, deterministic=False):
        return np.array([len(mask) - 1, 0])


def test_realtime_attacker_env():
    np.random.seed(0)
    env = AttackerEnv("train-gen", defender=SweepDefender())
    policy = GreedyAttacker()
    for _ in range(3):
        obs, done, total_dt = env.reset(), False, 0.0
        policy.reset({"action_list": env.sim.action_list})
        while not done:
            obs, r, done, info = env.step(policy.act(obs, env.host_mask()))
            total_dt += info["dt"]
        assert abs(total_dt - env.game.max_time) < 1e-6
    print("2c. attacker env: episodes last max_time, dt sums to it")


def test_selfplay_loop():
    import torch
    from policies.learned import LearnedPolicy
    from trainer import Agent, play_each_other
    np.random.seed(0)
    torch.manual_seed(0)
    env = DefenderEnv("train-gen")
    att_obs, _ = env.attacker_view()
    defender = Agent(LearnedPolicy.for_env(env))
    attacker = Agent(LearnedPolicy(att_obs.shape[1], len(env.sim.action_list)))
    d_r, a_r, breached = play_each_other(env, defender, attacker)
    for agent in (defender, attacker):
        n = len(agent.rewards)
        assert n == len(agent.obs) == len(agent.actions) == len(agent.dts) > 0
        assert agent.dones[-1] and not any(agent.dones[:-1])
        assert abs(sum(agent.dts) - env.max_time) < 1e-6, sum(agent.dts)
    assert abs(sum(defender.rewards) - d_r) < 1e-6
    # The two agents decide at different rates: that is the point of real time.
    print(f"2d. self-play: defender {len(defender.rewards)} decisions, "
          f"attacker {len(attacker.rewards)} decisions, dt sums match")
    defender.update()
    attacker.update()
    print("2e. PPO update on the real-time rollouts runs")


if __name__ == "__main__":
    test_turn_based_matches_original()
    test_realtime_defender_env()
    test_false_restore_penalty()
    test_restore_requires_alert()
    test_policy_heads()
    test_realtime_attacker_env()
    test_selfplay_loop()
    print("\nall checks passed")
