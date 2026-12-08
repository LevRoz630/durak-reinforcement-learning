"""Neural Fictitious Self-Play (Heinrich and Silver 2016).

Two networks (both the shared 2x256 body): a best-response Q-network trained by double
DQN on a circular replay buffer of all transitions, and an average-policy network
trained by supervised classification (masked cross-entropy) on a reservoir buffer of the
agent's own best-response actions. At the start of every game each seat independently
plays its best response (epsilon-greedy Q) with probability eta (the anticipatory
parameter, 0.1) and otherwise samples from the average policy for the whole game. The
game is symmetric, so both seats share one set of networks (one NFSP agent playing
itself). NFSP's output, and what is evaluated, is the average policy, sampled.

From the paper's Leduc setup, scaled: eta 0.1, minibatch 128, one RL and one SL update
per 64 transitions (the paper does 2 updates per 128 steps), replay 200,000, reservoir
1,000,000 (the paper's 2M does not fit the 1 GB memory limit; observations are stored as
exact uint8), epsilon 0.06 decaying linearly to 0.001 over the budget (OpenSpiel's
NFSP defaults), target network refresh every 19,200 transitions (OpenSpiel). Adam
instead of plain SGD: RL lr 2.5e-4 (as the DQN control), SL lr 1e-4; gamma 0.99 and
Huber loss as the DQN control."""

import numpy as np
import torch
import torch.nn as nn

from engine.fast_game_state import ACTION_DIM
from engine.obs_encode import OBS_DIM
from training.common import NEG, SampleNet, mlp, pack_obs, unpack_obs
from training.runner import play_games

_BITS = np.int64(1) << np.arange(ACTION_DIM, dtype=np.int64)


def pack_masks(m: np.ndarray) -> np.ndarray:
    return (m.astype(np.int64) * _BITS).sum(-1)


def unpack_masks(b: np.ndarray) -> np.ndarray:
    return ((b[:, None] >> np.arange(ACTION_DIM)) & 1).astype(np.bool_)


class Replay:
    def __init__(self, cap: int, rng):
        self.cap, self.rng, self.n, self.pos = cap, rng, 0, 0
        self.obs = np.zeros((cap, OBS_DIM), np.uint8)
        self.nobs = np.zeros((cap, OBS_DIM), np.uint8)
        self.act = np.zeros(cap, np.int64)
        self.rew = np.zeros(cap, np.float32)
        self.done = np.zeros(cap, np.float32)
        self.nmask = np.zeros(cap, np.int64)

    def push_many(self, obs, act, rew, nobs, done, nmask):
        k = len(act)
        idx = (self.pos + np.arange(k)) % self.cap
        self.obs[idx], self.nobs[idx], self.act[idx] = obs, nobs, act
        self.rew[idx], self.done[idx], self.nmask[idx] = rew, done, nmask
        self.pos = (self.pos + k) % self.cap
        self.n = min(self.n + k, self.cap)

    def sample(self, b):
        i = self.rng.integers(0, self.n, size=b)
        return (unpack_obs(self.obs[i]), self.act[i], self.rew[i], unpack_obs(self.nobs[i]),
                self.done[i], unpack_masks(self.nmask[i]))


class Reservoir:
    def __init__(self, cap: int, rng):
        self.cap, self.rng, self.n, self.seen = cap, rng, 0, 0
        self.obs = np.zeros((cap, OBS_DIM), np.uint8)
        self.act = np.zeros(cap, np.int64)
        self.mask = np.zeros(cap, np.int64)

    def add(self, obs, act, mask):
        if self.n < self.cap:
            j = self.n
            self.n += 1
        else:
            j = self.rng.integers(0, self.seen + 1)
        self.seen += 1
        if j < self.cap:
            self.obs[j], self.act[j], self.mask[j] = obs, act, mask

    def sample(self, b):
        i = self.rng.integers(0, self.n, size=b)
        return unpack_obs(self.obs[i]), self.act[i], unpack_masks(self.mask[i])


class NFSPPolicy:
    """Per game and seat: best response (eps-greedy Q) with prob eta, else average policy."""

    needs_obs = True

    def __init__(self, q, pi, eta: float, epsilon: float, seed: int):
        self.q, self.pi, self.eta, self.epsilon = q, pi, eta, epsilon
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator().manual_seed(seed)
        self.name = "nfsp"

    def act(self, states, players, obs, masks, legal):
        n = len(states)
        br = np.empty(n, dtype=bool)
        for i, (s, p) in enumerate(zip(states, players)):
            modes = getattr(s, "_nfsp_mode", None)
            if modes is None:
                modes = s._nfsp_mode = [self.rng.random() < self.eta, self.rng.random() < self.eta]
            br[i] = modes[p]
        o = torch.from_numpy(obs)
        m = torch.from_numpy(masks)
        with torch.no_grad():
            q = self.q(o).masked_fill(~m, NEG)
            a_br = q.argmax(1).numpy()
            logits = self.pi(o).masked_fill(~m, NEG)
            a_pi = torch.multinomial(torch.softmax(logits, 1), 1, generator=self.gen).squeeze(1).numpy()
        a = np.where(br, a_br, a_pi)
        for i in np.flatnonzero(br & (self.rng.random(n) < self.epsilon)):
            c = np.flatnonzero(masks[i])
            a[i] = c[self.rng.integers(len(c))]
        return a, {"br": br.astype(np.int8)}


class NFSP:
    name = "nfsp"

    def __init__(self, seed: int, budget: int, games_per_iter: int = 64, eta: float = 0.1,
                 eps_start: float = 0.06, eps_end: float = 0.001, replay_cap: int = 200_000,
                 reservoir_cap: int = 1_000_000, batch: int = 128, learn_every: int = 64,
                 target_every: int = 19_200, rl_lr: float = 2.5e-4, sl_lr: float = 1e-4,
                 gamma: float = 0.99, min_buffer: int = 1_000):
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.q, self.q_target, self.pi = mlp(OBS_DIM, ACTION_DIM), mlp(OBS_DIM, ACTION_DIM), mlp(OBS_DIM, ACTION_DIM)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=rl_lr)
        self.pi_opt = torch.optim.Adam(self.pi.parameters(), lr=sl_lr)
        self.replay = Replay(replay_cap, self.rng)
        self.reservoir = Reservoir(reservoir_cap, self.rng)
        self.pol = NFSPPolicy(self.q, self.pi, eta, eps_start, seed + 1)
        self.budget, self.games_per_iter = budget, games_per_iter
        self.eps = (eps_start, eps_end)
        self.batch, self.learn_every, self.target_every = batch, learn_every, target_every
        self.gamma, self.min_buffer = gamma, min_buffer
        self.games = self.steps = 0

    def _rl_step(self) -> float:
        o, a, r, no, d, nm = (torch.from_numpy(x) for x in self.replay.sample(self.batch))
        q = self.q(o).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            best = self.q(no).masked_fill(~nm, NEG).argmax(1, keepdim=True)
            target = r + self.gamma * self.q_target(no).gather(1, best).squeeze(1) * (1 - d)
        loss = nn.functional.smooth_l1_loss(q, target)
        self.q_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.q_opt.step()
        return loss.item()

    def _sl_step(self) -> float:
        o, a, m = (torch.from_numpy(x) for x in self.reservoir.sample(self.batch))
        loss = nn.functional.cross_entropy(self.pi(o).masked_fill(~m, NEG), a)
        self.pi_opt.zero_grad()
        loss.backward()
        self.pi_opt.step()
        return loss.item()

    def train_chunk(self) -> dict:
        n = min(self.games_per_iter, self.budget - self.games)
        s, e = self.eps
        self.pol.epsilon = s + (e - s) * self.games / self.budget
        seeds = [int(x) for x in self.rng.integers(2**31, size=n)]
        _, trajs = play_games(seeds, [(self.pol, self.pol)] * n, width=n, record=[self.pol],
                              final_obs=True)
        rl, sl = [], []
        for t in trajs:
            T = len(t.actions)
            po = pack_obs(t.obs)
            pm = pack_masks(t.masks)
            nobs = np.concatenate([po[1:], pack_obs(t.final_obs[None])])
            nmask = np.append(pm[1:], 0)
            rew = np.zeros(T, np.float32)
            rew[-1] = t.reward
            done = np.zeros(T, np.float32)
            done[-1] = 1.0
            for i in np.flatnonzero(t.extras["br"]):
                self.reservoir.add(po[i], t.actions[i], pm[i])
            # Push the trajectory in segments that end where a learning step is due, so the
            # updates see the same buffer contents as pushing one transition at a time.
            i = 0
            while i < T:
                k = min(T - i, self.learn_every - self.steps % self.learn_every)
                self.replay.push_many(po[i:i + k], t.actions[i:i + k], rew[i:i + k], nobs[i:i + k],
                                      done[i:i + k], nmask[i:i + k])
                before = self.steps
                self.steps += k
                i += k
                if self.steps % self.learn_every == 0 and self.replay.n >= self.min_buffer:
                    rl.append(self._rl_step())
                    if self.reservoir.n >= self.min_buffer:
                        sl.append(self._sl_step())
                if self.steps // self.target_every > before // self.target_every:
                    self.q_target.load_state_dict(self.q.state_dict())
        self.games += n
        return {"rl_loss": float(np.mean(rl)) if rl else float("nan"),
                "sl_loss": float(np.mean(sl)) if sl else float("nan"),
                "epsilon": self.pol.epsilon, "reservoir": self.reservoir.n}

    def eval_policy(self):
        """NFSP's output: the average policy, sampled."""
        return SampleNet(self.pi, seed=12345)

    def save(self, path: str) -> None:
        torch.save({"q": self.q.state_dict(), "pi": self.pi.state_dict(), "games": self.games}, path)
