import numpy as np
import torch
import torch.nn as nn

from .base import Policy


class JointDist:
    """One softmax over every (host, kind) pair: the original head. Kept so old
    checkpoints still load and run."""

    def __init__(self, logits, n_kinds):
        self.cat = torch.distributions.Categorical(logits=logits)
        self.k = n_kinds

    def _pair(self, idx):
        return torch.stack([idx // self.k, idx % self.k], dim=-1)

    def sample(self):
        return self._pair(self.cat.sample())

    def mode(self):
        return self._pair(self.cat.probs.argmax(-1))

    def log_prob(self, actions):
        return self.cat.log_prob(actions[:, 0] * self.k + actions[:, 1])

    def entropy(self):
        return self.cat.entropy()


class FactoredDist:
    """P(host) * P(kind | host): first which host to act on, then what to do to
    it. Each factor is its own softmax, so the kind choice for a host does not
    compete with how many other hosts there are, and illegal kinds can be
    masked per host."""

    def __init__(self, host_logits, kind_logits):
        self.host = torch.distributions.Categorical(logits=host_logits)   # (B, N)
        self.kind = torch.distributions.Categorical(logits=kind_logits)   # (B, N, K)
        self.kind_logp = torch.log_softmax(kind_logits, dim=-1)

    def sample(self):
        h = self.host.sample()
        k = self.kind.sample().gather(1, h[:, None]).squeeze(1)
        return torch.stack([h, k], dim=-1)

    def mode(self):
        h = self.host.probs.argmax(-1)
        k = self.kind.probs.argmax(-1).gather(1, h[:, None]).squeeze(1)
        return torch.stack([h, k], dim=-1)

    def log_prob(self, actions):
        h, k = actions[:, 0], actions[:, 1]
        kind_logp = self.kind_logp[torch.arange(len(h)), h, k]
        return self.host.log_prob(h) + kind_logp

    def entropy(self):
        return self.host.entropy() + (self.host.probs * self.kind.entropy()).sum(-1)


class EntityPolicyNet(nn.Module):
    def __init__(self, n_features, n_kinds, d=64, heads=4, factored=True):
        super().__init__()
        self.n_kinds = n_kinds
        self.factored = factored
        self.encode = nn.Sequential(nn.Linear(n_features, d), nn.ReLU(), nn.Linear(d, d))
        self.attn = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.0,
                                               batch_first=True)
        if factored:
            self.host_head = nn.Linear(d, 1)
            self.kind_head = nn.Linear(d, n_kinds)
        else:
            self.actor = nn.Linear(d, n_kinds)
        self.critic = nn.Linear(d, 1)

    def forward(self, obs, mask, kind_mask=None):
        """mask: (B, N) real hosts. kind_mask: optional (B, N, K), which kinds
        are legal on which host. Returns (head outputs, value)."""
        x = self.attn(self.encode(obs), src_key_padding_mask=~mask)
        m = mask[..., None].float()
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1.0)
        value = self.critic(pooled).squeeze(-1)
        if self.factored:
            host_logits = self.host_head(x).squeeze(-1).masked_fill(~mask, -1e9)
            kind_logits = self.kind_head(x)
            if kind_mask is not None:
                kind_logits = kind_logits.masked_fill(~kind_mask, -1e9)
            return (host_logits, kind_logits), value
        logits = self.actor(x).masked_fill(~mask[..., None], -1e9)
        if kind_mask is not None:
            logits = logits.masked_fill(~kind_mask, -1e9)
        return logits.flatten(1), value


class LearnedPolicy(Policy):
    """`gate = (kind, feature)` makes `kind` legal on a host only when that
    host's observation feature is > 0. The defender uses (RESTORE, ALERT): it
    may restore only hosts it has seen alert. The network can never pick an
    illegal action, so it cannot learn to restore blindly."""

    def __init__(self, n_features, n_kinds, d=64, heads=4, factored=True, gate=None):
        self.config = dict(n_features=n_features, n_kinds=n_kinds, d=d, heads=heads,
                           factored=factored, gate=list(gate) if gate else None)
        self.gate = tuple(gate) if gate else None
        self.net = EntityPolicyNet(n_features, n_kinds, d, heads, factored)

    @classmethod
    def for_env(cls, env, **kwargs):
        kwargs.setdefault("gate", getattr(env, "restore_gate", None))
        return cls(env.observation_space.shape[1], int(env.action_space.nvec[1]), **kwargs)

    def _kind_mask(self, obs):
        if self.gate is None:
            return None
        kind, feature = self.gate
        kind_mask = torch.ones(obs.shape[0], obs.shape[1], self.net.n_kinds, dtype=torch.bool)
        kind_mask[..., kind] = obs[..., feature] > 0
        return kind_mask

    def distribution(self, obs, mask):
        out, value = self.net(obs, mask, self._kind_mask(obs))
        if self.net.factored:
            return FactoredDist(*out), value
        return JointDist(out, self.net.n_kinds), value

    @torch.no_grad()
    def act(self, obs, mask, deterministic=False):
        obs_t = torch.as_tensor(obs, dtype=torch.float32)[None]
        mask_t = torch.as_tensor(mask, dtype=torch.bool)[None]
        dist, _ = self.distribution(obs_t, mask_t)
        action = dist.mode() if deterministic else dist.sample()
        return action[0].numpy()

    def evaluate(self, obs, mask, actions):
        dist, value = self.distribution(obs, mask)
        return dist.log_prob(actions.long()), dist.entropy(), value

    def save(self, path):
        torch.save({"config": self.config, "state": self.net.state_dict()}, path)

    def load(self, path):
        self.net.load_state_dict(torch.load(path)["state"])

    @classmethod
    def from_file(cls, path):
        ckpt = torch.load(path)
        config = dict(ckpt["config"])
        config.setdefault("factored", False)   # checkpoints from before the factored head
        policy = cls(**config)
        policy.net.load_state_dict(ckpt["state"])
        return policy
