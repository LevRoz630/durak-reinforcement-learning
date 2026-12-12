"""PPO with illegal actions masked, by self-play (Schulman et al. 2017).

One network (2x256 MLP body) outputs 38 logits and a value. Illegal logits are set to
-1e9 before the softmax, both when acting and in the loss. Each iteration plays
`games_per_iter` games in which both seats are the current policy, records both seats'
decisions, computes GAE advantages per seat from the terminal reward (+1/0/-1, no
intermediate rewards), and runs `epochs` epochs of clipped-surrogate minibatch updates.

Self-play opponent: the current policy in both seats (not a snapshot pool). Reason: the
game is symmetric, the same policy is then learning from both seats (twice the data per
game), and PPO is on-policy, so data from both seats is exactly on-policy; a snapshot
pool would make the opponent's half of the data off-policy and would have to be thrown
away. Risk: cycling between strategies, which the learning curve against SimpleAgent
would show as non-monotone.

The same class runs the fine-tuning phase of "clone SimpleAgent, then RL" (init=path of
a cloned network, games_offset = games used for cloning)."""

import numpy as np
import torch
import torch.nn as nn

from engine.fast_game_state import ACTION_DIM
from engine.obs_encode import OBS_DIM
from training.common import SampleNet, masked_logits, mlp
from training.runner import history_dim, play_games


class PolicyValueNet(nn.Module):
    """38 logits + 1 value from the shared 2x256 body. hist_len > 0 adds the move history
    (night 2) to the input."""

    def __init__(self, hist_len: int = 0):
        super().__init__()
        self.net = mlp(OBS_DIM + history_dim(hist_len), ACTION_DIM + 1)

    def forward(self, x):
        return self.net(x)


class PPO:
    name = "ppo"

    def __init__(self, seed: int, budget: int, games_per_iter: int = 128, epochs: int = 4,
                 minibatch: int = 1024, lr: float = 3e-4, clip: float = 0.2, gamma: float = 1.0,
                 lam: float = 0.95, ent_coef: float = 0.01, vf_coef: float = 0.5,
                 max_grad_norm: float = 0.5, init: str | None = None, games_offset: int = 0,
                 hist_len: int = 0):
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.hist_len = hist_len
        self.net = PolicyValueNet(hist_len)
        if init:
            self.net.load_state_dict(torch.load(init, map_location="cpu")["state_dict"])
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)
        self.pol = SampleNet(self.net, seed=seed + 1)
        self.pol.hist_len = hist_len
        self.budget = budget
        self.games_per_iter, self.epochs, self.minibatch = games_per_iter, epochs, minibatch
        self.clip, self.gamma, self.lam = clip, gamma, lam
        self.ent_coef, self.vf_coef, self.max_grad_norm = ent_coef, vf_coef, max_grad_norm
        self.games = games_offset

    def train_chunk(self) -> dict:
        n = min(self.games_per_iter, self.budget - self.games)
        seeds = [int(x) for x in self.rng.integers(2**31, size=n)]
        self.net.eval()
        _, trajs = play_games(seeds, self.seat_policies(n), width=n, record=[self.pol])
        self.net.train()
        obs, masks, acts, logp, adv, ret = [], [], [], [], [], []
        for t in trajs:
            v = t.extras["value"].astype(np.float64)
            T = len(v)
            rewards = np.zeros(T)
            rewards[-1] = t.reward
            nxt = np.append(v[1:], 0.0)  # value after the last decision is 0 (terminal)
            delta = rewards + self.gamma * nxt - v
            a = np.zeros(T)
            g = 0.0
            for i in range(T - 1, -1, -1):
                g = delta[i] + self.gamma * self.lam * g
                a[i] = g
            obs.append(t.obs); masks.append(t.masks); acts.append(t.actions)
            logp.append(t.extras["logp"]); adv.append(a); ret.append(a + v)
        obs = torch.from_numpy(np.concatenate(obs))
        masks = torch.from_numpy(np.concatenate(masks))
        acts = torch.from_numpy(np.concatenate(acts))
        old_logp = torch.from_numpy(np.concatenate(logp)).float()
        adv = torch.from_numpy(np.concatenate(adv)).float()
        ret = torch.from_numpy(np.concatenate(ret)).float()
        N = len(acts)
        stats = {"pg_loss": [], "v_loss": [], "entropy": [], "approx_kl": [], "clipfrac": []}
        for _ in range(self.epochs):
            # Near-equal minibatches of at most `minibatch` (a leftover minibatch of one
            # sample would make the advantage std NaN; amendment 2).
            n_mb = -(-N // self.minibatch)
            for idx in np.array_split(self.rng.permutation(N), n_mb):
                idx = torch.from_numpy(idx)
                out = self.net(obs[idx])
                logits = masked_logits(out[:, :ACTION_DIM], masks[idx])
                logp_all = torch.log_softmax(logits, 1)
                new_logp = logp_all.gather(1, acts[idx].unsqueeze(1)).squeeze(1)
                p = logp_all.exp()
                entropy = -(p * torch.where(masks[idx], logp_all, torch.zeros_like(logp_all))).sum(1).mean()
                a = adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                ratio = (new_logp - old_logp[idx]).exp()
                pg = torch.max(-a * ratio, -a * ratio.clamp(1 - self.clip, 1 + self.clip)).mean()
                v_loss = 0.5 * ((out[:, ACTION_DIM] - ret[idx]) ** 2).mean()
                loss = pg + self.vf_coef * v_loss - self.ent_coef * entropy
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    stats["pg_loss"].append(pg.item())
                    stats["v_loss"].append(v_loss.item())
                    stats["entropy"].append(entropy.item())
                    stats["approx_kl"].append((old_logp[idx] - new_logp).mean().item())
                    stats["clipfrac"].append(((ratio - 1).abs() > self.clip).float().mean().item())
        self.games += n
        return {k: float(np.mean(v)) for k, v in stats.items()} | {"samples": N}

    def seat_policies(self, n: int) -> list:
        """Self-play: the current policy in both seats (overridden by the best response)."""
        return [(self.pol, self.pol)] * n

    def eval_policy(self):
        """The policy as trained: samples from the masked softmax (stochastic)."""
        self.net.eval()
        pol = SampleNet(self.net, seed=12345)
        pol.hist_len = self.hist_len
        return pol

    def save(self, path: str) -> None:
        torch.save({"state_dict": self.net.state_dict(), "games": self.games,
                    "hist_len": self.hist_len}, path)
