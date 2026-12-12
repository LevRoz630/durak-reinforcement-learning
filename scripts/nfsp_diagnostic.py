"""Exploratory (not preregistered): which part of a finished NFSP run plays well?

Evaluates three policies from one NFSP checkpoint against SimpleAgent with the
seat-swapped harness: the average policy sampled (NFSP's output, as in the main runs),
the average policy greedy (argmax), and the best-response Q-network greedy. Deals start
at 2*10^6, disjoint from the curve deals (10^6...) and the final deals (0...).

Usage: python scripts/nfsp_diagnostic.py runs/main_nfsp_s1/ckpt_400000.pt out.json [deals] [seed0]
"""
import json
import sys
import time

import torch

from engine.fast_game_state import ACTION_DIM
from engine.obs_encode import OBS_DIM
from training.common import GreedyNet, SampleNet, mlp
from training.runner import BatchSimple, evaluate_batch

torch.set_num_threads(1)
path, out = sys.argv[1], sys.argv[2]
deals = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
seed0 = int(sys.argv[4]) if len(sys.argv) > 4 else 2 * 10**6
ck = torch.load(path)
q, pi = mlp(OBS_DIM, ACTION_DIM), mlp(OBS_DIM, ACTION_DIM)
q.load_state_dict(ck["q"])
pi.load_state_dict(ck["pi"])
res = {"checkpoint": path, "games": ck["games"], "deals": deals, "seed0": seed0}
for name, pol in [("average_sampled", SampleNet(pi, seed=12345)),
                  ("average_greedy", SampleNet(pi, greedy=True)),
                  ("best_response_greedy", GreedyNet(q))]:
    t0 = time.time()
    ev = evaluate_batch(pol, BatchSimple(), deals, seed0=seed0)
    ev.pop("winners")
    ev["seconds"] = time.time() - t0
    res[name] = ev
    print(name, round(ev["score"], 4), [round(x, 4) for x in ev["score_ci95"]], flush=True)
json.dump(res, open(out, "w"), indent=1)
