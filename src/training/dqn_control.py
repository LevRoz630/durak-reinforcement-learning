"""DQN control: last night's double DQN (training/dqn_agent.py, training/train.py with
--opponent simple) on the batched runner.

Unchanged from last night: network (2x256 MLP), double DQN with masked targets, Huber
loss, gradient clipping 10, Adam lr 2.5e-4, gamma 0.99, replay 200,000, batch 64,
learning starts after 2,000 transitions, one gradient step per 2 agent transitions
(ratio 0.5), target sync every 2,000 transitions, epsilon 1.0 -> 0.05 linearly over the
first 40% of the game budget, opponent SimpleAgent, the agent's seat random per game.

Changed: games are played `chunk` at a time with the current epsilon-greedy network
(one batched network call per step), then the chunk's transitions are pushed in order
and trained on with the original schedule. The acting network is therefore up to one
chunk of games stale (last night it was updated during the game)."""

import numpy as np
import torch

from engine.fast_game_state import ACTION_DIM
from training.common import EpsGreedyNet, GreedyNet
from training.dqn_agent import DQNAgent
from training.replay_buffer import ReplayBuffer
from training.runner import BatchSimple, play_games


class DQNControl:
    name = "dqn"

    def __init__(self, seed: int, budget: int, chunk: int = 32, buffer_capacity: int = 200_000,
                 batch_size: int = 64, learning_starts: int = 2_000, train_freq: int = 2,
                 target_update_freq: int = 2_000, epsilon_start: float = 1.0,
                 epsilon_end: float = 0.05, epsilon_frac: float = 0.4, lr: float = 2.5e-4):
        torch.set_num_threads(1)
        self.rng = np.random.default_rng(seed)
        self.agent = DQNAgent(lr=lr, seed=seed)
        self.buf = ReplayBuffer(buffer_capacity, seed=seed)
        self.pol = EpsGreedyNet(self.agent.q_online, 1.0, seed=seed + 1)
        self.opp = BatchSimple()
        self.budget, self.chunk = budget, chunk
        self.batch_size, self.learning_starts = batch_size, learning_starts
        self.train_freq, self.target_update_freq = train_freq, target_update_freq
        self.eps = (epsilon_start, epsilon_end, max(1, int(epsilon_frac * budget)))
        self.games = 0
        self.steps = 0
        self.grad_steps = 0

    def epsilon(self) -> float:
        s, e, n = self.eps
        return max(e, s - (s - e) * self.games / n)

    def train_chunk(self) -> dict:
        n = min(self.chunk, self.budget - self.games)
        seeds = [int(x) for x in self.rng.integers(2**31, size=n)]
        seats = [(self.pol, self.opp) if self.rng.integers(2) == 0 else (self.opp, self.pol)
                 for _ in range(n)]
        self.pol.epsilon = self.epsilon()
        self.agent.q_online.eval()
        _, trajs = play_games(seeds, seats, width=n, record=[self.pol], final_obs=True)
        self.agent.q_online.train()
        losses = []
        zero_mask = np.zeros(ACTION_DIM, dtype=bool)
        for t in trajs:
            T = len(t.actions)
            for i in range(T):
                last = i == T - 1
                self.buf.push(t.obs[i], int(t.actions[i]), t.reward if last else 0.0,
                              t.final_obs if last else t.obs[i + 1], last,
                              zero_mask if last else t.masks[i + 1])
                self.steps += 1
                if len(self.buf) >= self.learning_starts and self.steps % self.train_freq == 0:
                    losses.append(self.agent.update(self.buf.sample(self.batch_size)))
                    self.grad_steps += 1
                if self.steps % self.target_update_freq == 0:
                    self.agent.sync_target()
        self.games += n
        return {"loss": float(np.mean(losses)) if losses else float("nan"),
                "epsilon": self.pol.epsilon, "grad_steps": self.grad_steps, "agent_steps": self.steps}

    def eval_policy(self):
        return GreedyNet(self.agent.q_online.eval())

    def save(self, path: str) -> None:
        self.agent.save(path)
