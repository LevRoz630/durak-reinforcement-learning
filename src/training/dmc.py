"""Deep Monte Carlo (DouZero, Zha et al. 2021) by self-play.

Q(s, a) is one network whose input is the observation concatenated with a one-hot
encoding of the action (38), output a scalar; to act, it scores every legal action of
a state in one batch. Targets are the final game outcome from the acting seat's view
(+1 win, 0 draw, -1 loss) for every decision of that seat, with no bootstrapping, and
the loss is the mean squared error. Actors are epsilon-greedy (epsilon 0.01 as in
DouZero) and both seats are the current network (self-play).

Scaled from DouZero: the 6x512 MLP and the LSTM over the move history are replaced by
the shared 2x256 body over the shared observation (no history); RMSprop as in DouZero
(lr 1e-4, alpha 0.99, eps 1e-5, gradient clipping 40), but minibatches of 512 decisions
instead of 32 unrolls of 100, and every decision is used for one gradient pass (games are
played `games_per_iter` at a time, then their decisions are shuffled and trained on
once), which mirrors DouZero's actor-learner queue where each sample is used about once."""

import numpy as np
import torch
import torch.nn as nn

from engine.fast_game_state import ACTION_DIM
from engine.obs_encode import OBS_DIM
from training.common import mlp
from training.runner import history_dim, play_games

EYE = np.eye(ACTION_DIM, dtype=np.float32)


class QsaNet(nn.Module):
    def __init__(self, hist_len: int = 0):
        super().__init__()
        self.net = mlp(OBS_DIM + history_dim(hist_len) + ACTION_DIM, 1)

    def forward(self, obs, act_onehot):
        return self.net(torch.cat([obs, act_onehot], 1)).squeeze(1)


class DMCPolicy:
    """Scores every legal action with Q(s, a) in one batch; epsilon-greedy."""

    needs_obs = True

    def __init__(self, net: QsaNet, epsilon: float, seed: int = 0, hist_len: int = 0):
        self.net, self.epsilon, self.hist_len = net, epsilon, hist_len
        self.rng = np.random.default_rng(seed)
        self.name = "dmc"

    def act(self, states, players, obs, masks, legal):
        rows, cols = np.nonzero(masks)
        with torch.no_grad():
            q = self.net(torch.from_numpy(obs[rows]), torch.from_numpy(EYE[cols])).numpy()
        n = len(masks)
        out = np.empty(n, dtype=np.int64)
        # rows are sorted; split into per-state groups
        bounds = np.searchsorted(rows, np.arange(n + 1))
        for i in range(n):
            lo, hi = bounds[i], bounds[i + 1]
            if self.epsilon > 0 and self.rng.random() < self.epsilon:
                out[i] = cols[lo + self.rng.integers(hi - lo)]
            else:
                out[i] = cols[lo + int(np.argmax(q[lo:hi]))]
        return out, None


class DMC:
    name = "dmc"

    def __init__(self, seed: int, budget: int, games_per_iter: int = 64, epsilon: float = 0.01,
                 lr: float = 1e-4, minibatch: int = 512, max_grad_norm: float = 40.0,
                 hist_len: int = 0):
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.hist_len = hist_len
        self.net = QsaNet(hist_len)
        self.opt = torch.optim.RMSprop(self.net.parameters(), lr=lr, alpha=0.99, eps=1e-5)
        self.pol = DMCPolicy(self.net, epsilon, seed=seed + 1, hist_len=hist_len)
        self.budget, self.games_per_iter = budget, games_per_iter
        self.minibatch, self.max_grad_norm = minibatch, max_grad_norm
        self.games = 0

    def train_chunk(self) -> dict:
        n = min(self.games_per_iter, self.budget - self.games)
        seeds = [int(x) for x in self.rng.integers(2**31, size=n)]
        _, trajs = play_games(seeds, [(self.pol, self.pol)] * n, width=n, record=[self.pol])
        obs = torch.from_numpy(np.concatenate([t.obs for t in trajs]))
        acts = torch.from_numpy(EYE[np.concatenate([t.actions for t in trajs])])
        g = torch.from_numpy(np.concatenate([np.full(len(t.actions), t.reward, np.float32) for t in trajs]))
        N = len(g)
        perm = torch.from_numpy(self.rng.permutation(N))
        losses = []
        for s in range(0, N, self.minibatch):
            idx = perm[s:s + self.minibatch]
            loss = ((self.net(obs[idx], acts[idx]) - g[idx]) ** 2).mean()
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
            self.opt.step()
            losses.append(loss.item())
        self.games += n
        return {"loss": float(np.mean(losses)), "samples": N}

    def eval_policy(self):
        return DMCPolicy(self.net, 0.0, hist_len=self.hist_len)

    def save(self, path: str) -> None:
        torch.save({"state_dict": self.net.state_dict(), "games": self.games,
                    "hist_len": self.hist_len}, path)
