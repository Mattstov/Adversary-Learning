import gym
import numpy as np
from gym import spaces

from nasimemu.env import NASimEmuEnv
from nasimemu.nasim.envs.action import (Exploit, NoOp, OSScan, PrivilegeEscalation,
                                        ProcessScan, ServiceScan, SubnetScan)
from nasimemu.nasim.envs.host_vector import HostVector
from nasimemu.nasim.envs.utils import AccessLevel
from nasimemu.nasim.scenarios.benchmark import AVAIL_GEN_BENCHMARKS

from policies import RandomAttacker, SweepDefender

NOOP, MONITOR, RESTORE = 0, 1, 2
N_FEATURES = 6   # per host: exists, sensitive, alert, restored, staleness, time used
ALERT_FEATURE = 2
DEFENDER_COSTS = {NOOP: 0.0, MONITOR: 0.01, RESTORE: 0.1}
ATTACKER_COST = 0.01
# Shaping for Restore, on top of the flat DEFENDER_COSTS above (which charge
# every Restore the same). Judged when the Restore finishes:
#   INFORMED_RESTORE_BONUS  the host was compromised AND already showed an alert
#                           (the defender Monitored it first, then acted on it)
#   FALSE_RESTORE_COST      the host was not compromised (a false positive)
# A blind Restore that happens to hit a compromised host gets neither: it still
# removes the attacker, but is not rewarded as if it were a decision. The
# penalty is mild on purpose (a harsh one made the defender stop restoring);
# the bonus is what steers it towards Monitor-then-Restore.
INFORMED_RESTORE_BONUS = 0.5
FALSE_RESTORE_COST = 0.2

# --- Time -------------------------------------------------------------------
# The game runs on a simulated clock, not in lockstep turns. Every action takes
# time; its effect lands when it finishes, and the other side keeps acting
# meanwhile. An agent is asked for a new action only when its last one is done.
MAX_TIME = 100.0                                    # an episode lasts this long
DEFENDER_DURATIONS = {NOOP: 1.0, MONITOR: 1.0, RESTORE: 6.0}
ATTACKER_DURATIONS = {ServiceScan: 2.0, OSScan: 2.0, ProcessScan: 3.0,
                      SubnetScan: 4.0, Exploit: 5.0, PrivilegeEscalation: 8.0}
ATTACKER_NOOP_DURATION = 1.0                        # a padded-row action just waits
STALE_AFTER = 30.0   # a host not monitored for this long counts as fully stale (obs feature 4)

# Pass as DefenderEnv(..., **TURN_BASED) for the old behaviour: every action
# takes exactly 1, so both sides act once per tick. Used as a regression check.
TURN_BASED = dict(defender_durations={k: 1.0 for k in DEFENDER_COSTS},
                  attacker_durations={}, attacker_noop_duration=1.0)

# Generated topologies (NASim's ScenarioGenerator, run by NASimEmu on every reset).
# Each network = internet -> DMZ -> sensitive subnet, plus a binary tree of user
# subnets whose count/sizes are random each reset; one random user subnet holds
# the goal hosts. train-gen and test-gen are identical except for host count, so
# OS/services/exploits (the attacker's action list and observation width) match.
# base_host_value 0: only goal hosts have value > 0, which is what exposure and
# "breached" count as sensitive (with the default of 1, every host would count).
_GEN_BASE = {**AVAIL_GEN_BENCHMARKS["medium-gen-rgoal"],  # 2 OS, 5 services, random goal
             "base_host_value": 0.0, "host_discovery_value": 0.0,
             "address_space_bounds": (12, 6)}             # same for both: same vector width
AVAIL_GEN_BENCHMARKS["train-gen"] = {**_GEN_BASE, "name": "train-gen", "num_hosts": 8}
AVAIL_GEN_BENCHMARKS["test-gen"] = {**_GEN_BASE, "name": "test-gen", "num_hosts": 16}

# One preset per network size, for testing (and training) across sizes:
# gen-4 ... gen-32. Same OS/services/exploits and vector width as the two above.
SIZES = (4, 6, 8, 12, 16, 24, 32)
for _n in SIZES:
    AVAIL_GEN_BENCHMARKS[f"gen-{_n}"] = {**_GEN_BASE, "name": f"gen-{_n}", "num_hosts": _n}

for _n in (48, 64):
    AVAIL_GEN_BENCHMARKS[f"gen-{_n}"] = {**_GEN_BASE, "name": f"gen-{_n}", "num_hosts": _n, "address_space_bounds": (20, 6)}
    
def chart_path(name, folder="charts"):
    """Where to save a chart: charts/<name>_<MM>_<DD>.png, e.g.
    charts/attacker_vs_none_11_10.png. A second run on the same day gets
    _2, then _3, ... so no chart is ever overwritten."""
    import datetime, os
    os.makedirs(folder, exist_ok=True)
    stem = f"{folder}/{name}_{datetime.date.today():%m_%d}"
    path, n = f"{stem}.png", 2
    while os.path.exists(path):
        path, n = f"{stem}_{n}.png", n + 1
    return path


def new_run_dir(name, folder="runs"):
    """Make a fresh folder for one training run: runs/<MM>_<DD>_<name>, e.g.
    runs/11_10_small_1000ep. A second run with the same name on the same day
    gets _2, then _3, ... so no trained agent is ever overwritten."""
    import datetime, os
    stem = f"{folder}/{datetime.date.today():%m_%d}_{name}"
    path, n = stem, 2
    while os.path.exists(path):
        path, n = f"{stem}_{n}", n + 1
    os.makedirs(path)
    return path


def latest_run(folder="runs"):
    """The most recently trained run folder (by when its agents were saved),
    or None if there is none yet."""
    import glob, os
    runs = [d for d in glob.glob(f"{folder}/*") if os.path.exists(f"{d}/defender.pt")]
    return max(runs, key=lambda d: os.path.getmtime(f"{d}/defender.pt")) if runs else None


def scenario_path(folder, name):
    """A generator preset name (e.g. train-gen), or several joined with ':'
    (e.g. gen-4:gen-8, NASimEmu then picks one at random on every reset), is
    passed to NASimEmu as is; anything else is a scenario file in `folder`."""
    if all(part in AVAIL_GEN_BENCHMARKS for part in name.split(":")):
        return name
    return f"{folder}/{name}.v2.yaml"


class DefenderEnv(gym.Env):
    """The game itself (clock, both sides' in-flight actions, rewards), seen
    from the defender: step(action) issues the defender's action, runs the
    clock until the defender is free to decide again, and returns the reward
    earned meanwhile. The scripted attacker acts inside that wait.

    A step therefore covers a variable amount of game time: info["dt"] says how
    much, info["t"] is the clock. Trainers should discount by gamma ** dt.

    Lower-level API, used by the self-play trainer where both sides learn:
    issue(side, action), advance(), collect(side), is_idle(side), with side
    "def" or "att".
    """

    def __init__(self, scenario_path, attacker=None, max_hosts=50, max_time=MAX_TIME,
                 defender_costs=None, attacker_cost=ATTACKER_COST,
                 defender_durations=None, attacker_durations=None,
                 attacker_noop_duration=ATTACKER_NOOP_DURATION, duration_jitter=0.0,
                 false_restore_cost=FALSE_RESTORE_COST,
                 informed_restore_bonus=INFORMED_RESTORE_BONUS,
                 restore_requires_alert=True):
        self.max_hosts = max_hosts
        # Game rule: the defender may only Restore a host it has seen alert (a
        # Restore on any other host does nothing, like a NoOp). Learned policies
        # get the same rule as an action mask via `restore_gate`.
        self.restore_requires_alert = restore_requires_alert
        self.restore_gate = (RESTORE, ALERT_FEATURE) if restore_requires_alert else None
        self.false_restore_cost = false_restore_cost
        self.informed_restore_bonus = informed_restore_bonus
        self.max_time = float(max_time)
        self.defender_costs = defender_costs if defender_costs is not None else DEFENDER_COSTS
        self.attacker_cost = attacker_cost
        self.defender_durations = (defender_durations if defender_durations is not None
                                   else DEFENDER_DURATIONS)
        self.attacker_durations = (attacker_durations if attacker_durations is not None
                                   else ATTACKER_DURATIONS)
        self.attacker_noop_duration = attacker_noop_duration
        self.duration_jitter = duration_jitter   # 0.2 = each duration varies +-20%
        self.attacker = attacker if attacker is not None else RandomAttacker()
        self.scripted_defender = None            # set by AttackerEnv
        self.sim = NASimEmuEnv(scenario_path, step_limit=None)

        self.observation_space = spaces.Box(0.0, 1.0, (max_hosts, N_FEATURES), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([max_hosts, 3])
        self.reset()

    def reset(self):
        self.new_game()
        return self._obs()

    def new_game(self):
        self.attacker_obs = self.sim.reset()
        self.hosts = [tuple(int(x) for x in a) for a in self.sim.host_index]
        assert len(self.hosts) <= self.max_hosts, "raise max_hosts"

        self.alert = np.zeros(self.max_hosts, dtype=np.float32)
        self.restored = np.zeros(self.max_hosts, dtype=np.float32)
        self.last_monitored = np.full(self.max_hosts, -np.inf)
        self.false_restores = 0
        self.informed_restores = 0
        self.t = 0.0
        self.done = False
        self.pending = {"def": None, "att": None}    # the action each side is performing
        self.acc = {"def": 0.0, "att": 0.0}          # reward earned since last collect()
        self.collected_at = {"def": 0.0, "att": 0.0}
        self.last_attack = None
        self.timeline = []
        self.attacker_view()
        self.attacker.reset({"action_list": self.sim.action_list})
        self._mark()

    # --- the clock ---------------------------------------------------------

    def is_idle(self, side):
        return self.pending[side] is None

    def issue(self, side, action):
        """Start an action. Its cost is paid now; its effect lands when it
        finishes. Attacker rows are resolved to addresses now, because the
        row order can change by the time the action completes."""
        assert self.pending[side] is None, f"{side} is still busy"
        row, kind = int(action[0]), int(action[1])
        if side == "def":
            if kind == RESTORE and self.restore_requires_alert and not (
                    row < len(self.hosts) and self.alert[row]):
                kind = NOOP   # nothing alerted there: not a legal Restore
            self.acc["def"] -= self.defender_costs[kind]
            duration = self.defender_durations[kind]
            target = row if row < len(self.hosts) else None
        elif row < len(self.attacker_rows):
            cls, params = self.sim.action_list[kind]
            self.acc["att"] -= self.attacker_cost * params["cost"]
            duration = self.attacker_durations.get(cls, 1.0)
            target = self.attacker_rows[row]
        else:
            duration, target, kind = self.attacker_noop_duration, None, None
        if self.duration_jitter:
            duration *= np.random.uniform(1 - self.duration_jitter, 1 + self.duration_jitter)
        self.pending[side] = {"finish": self.t + duration, "target": target, "kind": kind}

    def advance(self):
        """Jump the clock to the next time an action finishes (or the end of
        the episode), accrue exposure over the gap, and apply what finished.
        If both finish together the defender's lands first."""
        assert not self.done
        finishes = [p["finish"] for p in self.pending.values() if p]
        nxt = min(finishes) if finishes else self.max_time
        target = min(nxt, self.max_time)
        gap = target - self.t
        exposure = self._exposure()
        self.acc["def"] -= exposure * gap
        self.acc["att"] += exposure * gap
        self.t = target
        if nxt <= self.max_time:   # actions still in flight at the end never land
            for side, apply in (("def", self._apply_defender), ("att", self._apply_attacker)):
                p = self.pending[side]
                if p and p["finish"] <= target + 1e-9:
                    apply(p)
                    self.pending[side] = None
        self.done = self.t >= self.max_time
        self._mark()

    def collect(self, side):
        """(reward, elapsed game time) since this side last collected."""
        r, self.acc[side] = self.acc[side], 0.0
        dt, self.collected_at[side] = self.t - self.collected_at[side], self.t
        return r, dt

    def _apply_defender(self, p):
        row = p["target"]
        if row is None:
            return
        host = self._host(self.hosts[row])
        if p["kind"] == MONITOR:
            self.alert[row] = float(host.compromised)
            self.last_monitored[row] = self.t
        elif p["kind"] == RESTORE:
            if not host.compromised:   # judged when the Restore finishes
                self.false_restores += 1
                self.acc["def"] -= self.false_restore_cost
            elif self.alert[row]:      # compromised, and the defender had seen it
                self.informed_restores += 1
                self.acc["def"] += self.informed_restore_bonus
            host.compromised = False
            host.access = 0
            self.alert[row] = 0.0
            self.restored[row] = 1.0

    def _apply_attacker(self, p):
        # NASim judges the action against the network as it is NOW, so e.g. an
        # exploit launched from a pivot that was restored meanwhile fails.
        if p["target"] is None:
            self.last_attack = None
            self.attacker_obs, _, _, _ = self.sim.step(NoOp())
        else:
            self.last_attack = (p["target"], p["kind"])
            self.attacker_obs, _, _, _ = self.sim.step(self.last_attack)

    def _run(self, who):
        """Run the clock until `who` ("def" or "att") is free to decide again
        or the episode ends. The other side is scripted and re-acts whenever
        it is idle."""
        other = "att" if who == "def" else "def"
        while True:
            if self.is_idle(other):
                self._scripted_act(other)
            self.advance()
            if self.done or self.is_idle(who):
                return

    def _scripted_act(self, side):
        if side == "att":
            obs, mask = self.attacker_view()
            self.issue("att", self.attacker.act(obs, mask))
        else:
            self.issue("def", self.scripted_defender.act(self._obs(), self.host_mask()))

    def _mark(self):
        self.timeline.append((self.t, self._exposure(), len(self._sensitive_compromised())))

    def curve(self, key="exposure", n=None):
        """The episode as n samples, one per time unit (value at t = 1, 2, ...).
        key is "exposure" or "breached". Every episode has the same length, so
        curves can be averaged across episodes."""
        n = n or int(self.max_time)
        col = {"exposure": 1, "breached": 2}[key]
        out, i = [], 0
        for k in range(1, n + 1):
            while i + 1 < len(self.timeline) and self.timeline[i + 1][0] <= k:
                i += 1
            out.append(self.timeline[i][col])
        return out

    # --- gym interface -----------------------------------------------------

    def step(self, action):
        self.issue("def", action)
        self._run("def")
        r, dt = self.collect("def")
        return self._obs(), r, self.done, self._info(dt)

    def _info(self, dt):
        return {"breached": len(self._sensitive_compromised()),
                "exposure": self._exposure(), "dt": dt, "t": self.t,
                "false_restores": self.false_restores,
                "informed_restores": self.informed_restores}

    def attacker_view(self):
        rows = [r for r in self.attacker_obs[:-1] if HostVector(r).address != (0, 0)]
        self.attacker_rows = [tuple(int(x) for x in HostVector(r).address) for r in rows]
        assert len(rows) <= self.max_hosts, "raise max_hosts"
        obs = np.zeros((self.max_hosts, self.attacker_obs.shape[1]), dtype=np.float32)
        obs[:len(rows)] = rows
        return obs, np.arange(self.max_hosts) < len(rows)

    def host_mask(self):
        return np.arange(self.max_hosts) < len(self.hosts)

    def action_masks(self):
        return np.concatenate([self.host_mask(), np.ones(3, dtype=bool)])

    def _host(self, addr):
        return self.sim.env.current_state.get_host(addr)

    def _sensitive_compromised(self):
        return {a for a in self.hosts if self._host(a).value > 0 and self._host(a).compromised}

    def _exposure(self):
        values = [(self._host(a).value, self._host(a).access) for a in self.hosts]
        total = sum(v for v, _ in values if v > 0)
        if total == 0:
            return 0.0
        return float(sum(v * acc / AccessLevel.ROOT for v, acc in values if v > 0) / total)

    def _obs(self):
        """Per host: exists, sensitive, alert (from the last MONITOR), restored,
        staleness (time since last MONITOR, 1 = never or STALE_AFTER ago),
        and the fraction of the episode used."""
        obs = np.zeros((self.max_hosts, N_FEATURES), dtype=np.float32)
        n = len(self.hosts)
        for i, addr in enumerate(self.hosts):
            obs[i, 0] = 1.0
            obs[i, 1] = float(self._host(addr).value > 0)
        obs[:, 2] = self.alert
        obs[:, 3] = self.restored
        obs[:n, 4] = np.minimum(1.0, (self.t - self.last_monitored[:n]) / STALE_AFTER)
        obs[:n, 5] = self.t / self.max_time
        return obs


class AttackerEnv(gym.Env):
    """The same game seen from the attacker: step(action) issues the attacker's
    action and runs the clock until the attacker can decide again. The scripted
    defender acts inside that wait. See DefenderEnv for the info fields."""

    def __init__(self, scenario_path, defender=None, max_hosts=50, max_time=MAX_TIME,
                 defender_costs=None, attacker_cost=ATTACKER_COST, **time_kwargs):
        self.defender = defender if defender is not None else SweepDefender()
        self.game = DefenderEnv(scenario_path, max_hosts=max_hosts, max_time=max_time,
                                defender_costs=defender_costs, attacker_cost=attacker_cost,
                                **time_kwargs)
        self.game.scripted_defender = self.defender
        self.reset()
        n_features = self.attacker_obs.shape[1]
        self.observation_space = spaces.Box(0.0, np.inf, (max_hosts, n_features), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([max_hosts, len(self.game.sim.action_list)])

    @property
    def sim(self):
        return self.game.sim

    def reset(self):
        self.game.new_game()
        self.defender.reset()
        self.attacker_obs, self.mask = self.game.attacker_view()
        return self.attacker_obs

    def step(self, action):
        self.game.issue("att", action)
        self.game._run("att")
        r, dt = self.game.collect("att")
        self.attacker_obs, self.mask = self.game.attacker_view()
        return self.attacker_obs, r, self.game.done, self.game._info(dt)

    def curve(self, key="exposure", n=None):
        return self.game.curve(key, n)

    def host_mask(self):
        return self.mask

    def action_masks(self):
        return np.concatenate([self.mask, np.ones(self.action_space.nvec[1], dtype=bool)])


if __name__ == "__main__":
    import sys
    from gym.utils.env_checker import check_env

    folder = sys.argv[1] if len(sys.argv) > 1 else "scenarios"
    small = f"{folder}/sm_entry_dmz_one_subnet.v2.yaml"
    medium = f"{folder}/md_entry_dmz_one_subnet.v2.yaml"

    for name, make in [("DefenderEnv", DefenderEnv), ("AttackerEnv", AttackerEnv)]:
        env = make(small)
        check_env(env)
        print(f"{name} 1. gym checker passed")

        obs = env.reset()
        assert env.observation_space.contains(obs)
        print(f"{name} 2. reset passed")

        for _ in range(100):
            action = env.action_space.sample()
            action[0] = np.random.choice(np.flatnonzero(env.host_mask()))
            obs, r, done, info = env.step(action)
            assert env.observation_space.contains(obs)
            if done:
                obs = env.reset()
        print(f"{name} 3. 100 random steps passed")

        widths = {make(p).reset().shape[1] for p in (small, medium)}
        assert len(widths) == 1
        print(f"{name} 4. per-host feature width matches across sizes:", widths)
