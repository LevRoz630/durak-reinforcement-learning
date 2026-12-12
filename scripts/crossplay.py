"""Night 2: play two frozen policies against each other on the seat-swapped harness.

Usage (repo root, PYTHONPATH=src):
    python scripts/crossplay.py RUN_A MODE_A RUN_B MODE_B OUT.json [deals]
RUN is a run folder (its last.pt is used) or 'simple'. Deals 0..deals-1, seats swapped,
95% CI over deal pairs; the score is A's.
"""
import json
import sys
import time

import torch

from training.policies import load_policy
from training.runner import evaluate_batch

torch.set_num_threads(1)
ra, ma, rb, mb, out = sys.argv[1:6]
deals = int(sys.argv[6]) if len(sys.argv) > 6 else 2000
t0 = time.time()
ev = evaluate_batch(load_policy(ra, ma), load_policy(rb, mb), deals, seed0=0)
w = ev.pop("winners")
# per-deal results of A (1 win, 0.5 draw, 0 loss), deal k = games 2k (A in seat 0), 2k+1
ev["a_results"] = [0.5 if x == 2 else float(x == (i % 2)) for i, x in enumerate(w)]
ev |= {"a": ra, "a_mode": ma, "b": rb, "b_mode": mb, "seconds": time.time() - t0}
json.dump(ev, open(out, "w"), indent=1)
print(out, round(ev["score"], 4), [round(x, 4) for x in ev["score_ci95"]], flush=True)
