"""Pieces shared by the learners: network body, masking, batched network policies,
compact observation storage, and the training driver (checkpoints, evaluation, log)."""

import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from engine.fast_game_state import ACTION_DIM
from engine.obs_encode import OBS_DIM

HIDDEN = 256  # every learner uses the DQN control's body: 2 hidden layers of 256, ReLU
NEG = -1e9


def mlp(in_dim: int, out_dim: int, hidden: int = HIDDEN) -> nn.Sequential:
    """Same layout as training.dqn_agent.QNetwork.net."""
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, out_dim))


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~mask, NEG)


# Observations take values k/24 (k integer 0..144), so they are stored exactly as uint8 k.
def pack_obs(obs: np.ndarray) -> np.ndarray:
    return np.rint(obs * 24.0).astype(np.uint8)


def unpack_obs(packed: np.ndarray) -> np.ndarray:
    return packed.astype(np.float32) / np.float32(24.0)


# ---------------------------------------------------------------- batched policies
class GreedyNet:
    """Masked argmax over a network's outputs (Q-values or logits): deterministic."""

    needs_obs = True

    def __init__(self, net: nn.Module, name: str = "greedy"):
        self.net = net
        self.name = name

    def act(self, states, players, obs, masks, legal):
        with torch.no_grad():
            q = self.net(torch.from_numpy(obs)).numpy()
        q[~masks] = -np.inf
        return q.argmax(1), None


class EpsGreedyNet(GreedyNet):
    """Epsilon-greedy over a Q-network; epsilon may be changed between calls."""

    def __init__(self, net, epsilon: float, seed: int = 0):
        super().__init__(net, "eps-greedy")
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)

    def act(self, states, players, obs, masks, legal):
        a, _ = super().act(states, players, obs, masks, legal)
        explore = self.rng.random(len(a)) < self.epsilon
        for i in np.flatnonzero(explore):
            choices = np.flatnonzero(masks[i])
            a[i] = choices[self.rng.integers(len(choices))]
        return a, None


class SampleNet:
    """Samples from the masked softmax of a policy network (first ACTION_DIM outputs).
    Records log-probabilities and, if the network has a value output, values."""

    needs_obs = True

    def __init__(self, net: nn.Module, seed: int = 0, name: str = "sample", greedy: bool = False):
        self.net = net
        self.gen = torch.Generator().manual_seed(seed)
        self.name = name
        self.greedy = greedy

    def act(self, states, players, obs, masks, legal):
        with torch.no_grad():
            out = self.net(torch.from_numpy(obs))
            logits = masked_logits(out[:, :ACTION_DIM], torch.from_numpy(masks))
            logp_all = torch.log_softmax(logits, 1)
            if self.greedy:
                a = logits.argmax(1)
            else:
                a = torch.multinomial(logp_all.exp(), 1, generator=self.gen).squeeze(1)
            logp = logp_all.gather(1, a.unsqueeze(1)).squeeze(1)
        extras = {"logp": logp.numpy()}
        if out.shape[1] > ACTION_DIM:
            extras["value"] = out[:, ACTION_DIM].numpy()
        return a.numpy(), extras


# ---------------------------------------------------------------- driver
def checkpoint_schedule(budget: int, n_linear: int = 20) -> list[int]:
    """Game counts at which to evaluate (besides the start): 0.1%, 0.25%, 0.5%, 1%, 2%,
    3%, then every 5% of the budget."""
    early = [budget // 1000, budget // 400, budget // 200, budget // 100, budget // 50,
             3 * budget // 100]
    lin = [budget * i // n_linear for i in range(1, n_linear + 1)]
    return sorted(set(x for x in early + lin if x > 0))


def run_training(learner, budget: int, out: str, eval_deals: int = 500, eval_seed0: int = 10**6,
                 time_limit: float | None = None, opponent=None) -> None:
    """Drive learner.train_chunk() until `budget` games are played; at every checkpoint
    evaluate learner.eval_policy() against SimpleAgent with the batched seat-swapped
    harness (deals from eval_seed0, disjoint from the final-evaluation deals) and log.

    learner interface: games (int, games played so far, including any pretraining data),
    train_chunk() -> dict of diagnostics, eval_policy() -> batched policy, save(path)."""
    from training.runner import BatchSimple, evaluate_batch

    os.makedirs(out, exist_ok=True)
    sched = checkpoint_schedule(budget)
    log = open(os.path.join(out, "train_log.csv"), "a", newline="")
    w = csv.writer(log)
    if log.tell() == 0:
        w.writerow(["games", "score_vs_simple" if opponent is None else "score_vs_target", "ci_lo", "ci_hi", "win_rate", "draw_rate",
                    "train_seconds", "eval_seconds", "diag"])
    t0 = time.time()
    eval_time = 0.0
    diag_acc: dict = {}
    simple = BatchSimple() if opponent is None else opponent
    ci = 0
    while ci < len(sched) and sched[ci] <= learner.games:
        ci += 1
    def checkpoint():
        nonlocal eval_time, diag_acc
        te = time.time()
        ev = evaluate_batch(learner.eval_policy(), simple, eval_deals, eval_seed0)
        eval_time += time.time() - te
        diag = {k: float(np.mean(v)) for k, v in diag_acc.items()}
        diag_acc = {}
        w.writerow([learner.games, ev["score"], ev["score_ci95"][0], ev["score_ci95"][1],
                    ev["win_rate"], ev["draw_rate"], round(time.time() - t0 - eval_time, 1),
                    round(eval_time, 1), json.dumps(diag)])
        log.flush()
        learner.save(os.path.join(out, f"ckpt_{learner.games}.pt"))
        learner.save(os.path.join(out, "last.pt"))

    checkpoint()  # the starting point (untrained, or the clone for "bcppo")
    while learner.games < budget:
        d = learner.train_chunk()
        for k, v in d.items():
            diag_acc.setdefault(k, []).append(v)
        if ci < len(sched) and learner.games >= sched[ci]:
            while ci < len(sched) and learner.games >= sched[ci]:
                ci += 1
            checkpoint()
        if time_limit and time.time() - t0 > time_limit:
            break
    learner.save(os.path.join(out, "last.pt"))
    json.dump({"games": learner.games, "seconds": time.time() - t0, "eval_seconds": eval_time},
              open(os.path.join(out, "summary.json"), "w"), indent=1)
    log.close()
