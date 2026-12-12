"""Night 2: train a fresh best response against a frozen policy, to estimate how
exploitable that policy is.

The best response is PPO exactly as the PPO learner (same network, hyperparameters and
update), started from random weights, except that its opponent is the frozen target
instead of itself: in each iteration's games the best response sits in seat 0 in half
of the games and in seat 1 in the other half, and only its own decisions are recorded.
The learning curve evaluates it against the target (500 deals from 10^6, seats swapped);
the final evaluation plays the final network against the target on 2,000 deals from 0,
seats swapped, both sampled (as trained) and greedy.

Usage (repo root, PYTHONPATH=src):
    python -m training.best_response --target runs/main_ppo_s1 --target-mode default \
        --seed 1 --budget 400000 --out runs/br_ppo_s1
    (--target simple trains a best response against SimpleAgent)
"""

import argparse
import json
import os
import time

from training.common import SampleNet, run_training
from training.policies import load_policy
from training.ppo import PPO
from training.runner import evaluate_batch


class PPOBestResponse(PPO):
    name = "ppo_br"

    def __init__(self, seed: int, budget: int, target, **kw):
        super().__init__(seed, budget, **kw)
        self.target = target

    def seat_policies(self, n: int) -> list:
        return [(self.pol, self.target) if i % 2 == 0 else (self.target, self.pol) for i in range(n)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, help="run folder of the frozen policy, or 'simple'")
    ap.add_argument("--target-mode", default="default")
    ap.add_argument("--target-ckpt", default="last.pt")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--eval-deals", type=int, default=500)
    ap.add_argument("--final-deals", type=int, default=2000)
    ap.add_argument("--time-limit", type=float, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a) | {"learner": "ppo_br"}, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    # The target used in training games and the one used in evaluation are separate objects
    # with their own sampling generators, so evaluation never shifts the training games.
    target_train = load_policy(a.target, a.target_mode, a.target_ckpt, seed=10**4 + a.seed)
    target_eval = load_policy(a.target, a.target_mode, a.target_ckpt)
    br = PPOBestResponse(a.seed, a.budget, target_train)
    run_training(br, a.budget, a.out, eval_deals=a.eval_deals, time_limit=a.time_limit,
                 opponent=target_eval)
    res = {"target": a.target, "target_mode": a.target_mode, "target_ckpt": a.target_ckpt,
           "seed": a.seed, "games_trained": br.games, "budget": a.budget}
    for name, greedy in (("sampled", False), ("greedy", True)):
        t0 = time.time()
        pol = SampleNet(br.net.eval(), seed=12345, greedy=greedy)
        ev = evaluate_batch(pol, load_policy(a.target, a.target_mode, a.target_ckpt), a.final_deals, seed0=0)
        ev.pop("winners")
        res[name] = ev | {"seconds": time.time() - t0}
        print(name, json.dumps(ev), flush=True)
    json.dump(res, open(os.path.join(a.out, "final_eval.json"), "w"), indent=1)
