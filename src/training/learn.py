"""Train one learner at a game budget with checkpoints evaluated against SimpleAgent.

Usage: python -m training.learn --learner {dqn,dmc,ppo,nfsp,bcppo} --seed 1 --budget 100000 --out runs/x
"""

import argparse
import json
import os

from training.common import run_training


def make_learner(name: str, seed: int, budget: int, out: str, bc_games: int, **kw):
    if name == "dqn":
        from training.dqn_control import DQNControl
        return DQNControl(seed, budget, **kw)
    if name == "dmc":
        from training.dmc import DMC
        return DMC(seed, budget, **kw)
    if name == "ppo":
        from training.ppo import PPO
        return PPO(seed, budget, **kw)
    if name == "nfsp":
        from training.nfsp import NFSP
        return NFSP(seed, budget, **kw)
    if name == "bcppo":
        from training.bc import clone
        from training.ppo import PPO
        path = os.path.join(out, "clone.pt")
        if not os.path.exists(path):
            clone(bc_games, seed, out)
        return PPO(seed, budget, init=path, games_offset=bc_games, **kw)
    raise ValueError(name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--learner", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--bc-games", type=int, default=10_000)
    ap.add_argument("--eval-deals", type=int, default=500)
    ap.add_argument("--final-deals", type=int, default=2000)
    ap.add_argument("--time-limit", type=float, default=None)
    ap.add_argument("--kw", default="{}", help="JSON dict of learner hyperparameter overrides")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "config.json"), "w"), indent=1)
    learner = make_learner(a.learner, a.seed, a.budget, a.out, a.bc_games, **json.loads(a.kw))
    run_training(learner, a.budget, a.out, eval_deals=a.eval_deals, time_limit=a.time_limit)
    if a.final_deals:
        # Final evaluation of the final network: deals 0..final_deals-1 (disjoint from the
        # in-training deals, which start at 10^6), seats swapped, 95% CI over deal pairs.
        import time

        from training.runner import BatchSimple, evaluate_batch
        t0 = time.time()
        ev = evaluate_batch(learner.eval_policy(), BatchSimple(), a.final_deals, seed0=0)
        ev.pop("winners")
        ev |= {"learner": a.learner, "seed": a.seed, "games_trained": learner.games,
               "budget": a.budget, "seconds": time.time() - t0}
        json.dump(ev, open(os.path.join(a.out, "final_eval.json"), "w"), indent=1)
        print(json.dumps(ev))
