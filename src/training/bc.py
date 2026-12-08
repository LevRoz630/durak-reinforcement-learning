"""Behaviour cloning of SimpleAgent: the first phase of "clone SimpleAgent, then RL".

Plays `n_games` SimpleAgent-vs-SimpleAgent games (both seats recorded), then trains the
PPO policy-value network to predict SimpleAgent's move (cross-entropy over the masked
logits) and the game outcome from that seat (value head, mean squared error), so that
PPO fine-tuning starts with a policy that plays like SimpleAgent and a value head that
already predicts outcomes. These games count toward the learner's game budget.

Usage: python -m training.bc --games 10000 --seed 1 --out runs/x
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from engine.fast_game_state import ACTION_DIM
from training.common import GreedyNet, SampleNet, masked_logits
from training.ppo import PolicyValueNet
from training.runner import BatchSimple, evaluate_batch, play_games


class RecordedSimple(BatchSimple):
    needs_obs = True


def clone(n_games: int, seed: int, out: str, epochs: int = 3, minibatch: int = 512,
          lr: float = 1e-3, eval_deals: int = 500) -> dict:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    pol = RecordedSimple()
    seeds = [int(x) for x in rng.integers(2**31, size=n_games)]
    _, trajs = play_games(seeds, [(pol, pol)] * n_games, width=256, record=[pol])
    obs = torch.from_numpy(np.concatenate([t.obs for t in trajs]))
    masks = torch.from_numpy(np.concatenate([t.masks for t in trajs]))
    acts = torch.from_numpy(np.concatenate([t.actions for t in trajs]))
    z = torch.from_numpy(np.concatenate([np.full(len(t.actions), t.reward, np.float32) for t in trajs]))
    gen_s = time.time() - t0
    net = PolicyValueNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    N = len(acts)
    hist = []
    for ep in range(epochs):
        perm = torch.from_numpy(rng.permutation(N))
        ce_l, v_l, acc = [], [], []
        for s in range(0, N, minibatch):
            idx = perm[s:s + minibatch]
            out_ = net(obs[idx])
            logits = masked_logits(out_[:, :ACTION_DIM], masks[idx])
            ce = nn.functional.cross_entropy(logits, acts[idx])
            v = ((out_[:, ACTION_DIM] - z[idx]) ** 2).mean()
            loss = ce + 0.5 * v
            opt.zero_grad()
            loss.backward()
            opt.step()
            ce_l.append(ce.item()); v_l.append(v.item())
            acc.append((logits.argmax(1) == acts[idx]).float().mean().item())
        hist.append({"epoch": ep + 1, "ce": float(np.mean(ce_l)), "v_mse": float(np.mean(v_l)),
                     "train_acc": float(np.mean(acc))})
    net.eval()
    os.makedirs(out, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "games": n_games}, os.path.join(out, "clone.pt"))
    ev_greedy = evaluate_batch(GreedyNet(lambda x: net(x)[:, :ACTION_DIM]), BatchSimple(), eval_deals, 10**6)
    ev_sample = evaluate_batch(SampleNet(net, seed=12345), BatchSimple(), eval_deals, 10**6)
    res = {"games": n_games, "samples": N, "gen_seconds": gen_s, "seconds": time.time() - t0,
           "epochs": hist,
           "clone_greedy_vs_simple": {k: v for k, v in ev_greedy.items() if k != "winners"},
           "clone_sampled_vs_simple": {k: v for k, v in ev_sample.items() if k != "winners"}}
    json.dump(res, open(os.path.join(out, "clone.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(json.dumps(clone(a.games, a.seed, a.out), indent=1))
