"""Apply the preregistered Part B decision rule to results/main/B_h2_s{1,2,3}.json.
Usage: python scripts/analyze_B.py results/main/B_summary.json"""

import json
import os
import sys

seeds = (1, 2, 3)
res = {}
for s in seeds:
    p = f"results/main/B_h2_s{s}.json"
    if os.path.exists(p):
        res[s] = json.load(open(p))
out = {"seeds_present": sorted(res), "per_seed": {}}
for s, d in res.items():
    tl = f"results/main/h2_s{s}_summary.json"
    out["per_seed"][s] = {"score": d["score"], "ci95": d["score_ci95"], "win": d["win_rate"],
                          "draw": d["draw_rate"], "loss": d["loss_rate"],
                          "solver_fallbacks_a": d.get("solver_fallbacks_a"),
                          "solver_fallbacks_b": d.get("solver_fallbacks_b"),
                          "train_summary": json.load(open(tl)) if os.path.exists(tl) else None}
if len(res) == len(seeds):
    lo = [d["score_ci95"][0] for d in res.values()]
    hi = [d["score_ci95"][1] for d in res.values()]
    if all(x > 0.5 for x in lo):
        verdict = "supported"
    elif all(x < 0.5 for x in hi):
        verdict = "rejected"
    else:
        verdict = "mixed/inconclusive"
    out["mean_score_over_seeds"] = round(sum(d["score"] for d in res.values()) / len(res), 4)
    out["verdict"] = verdict
else:
    out["verdict"] = "incomplete"
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1))
