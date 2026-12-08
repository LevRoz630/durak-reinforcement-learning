"""Render the Part B results paragraph (markdown) from results/main/B_summary.json.
Usage: python scripts/write_B_section.py results/main/B_summary.json > runs/B_section.md
Prints only numbers present in the summary file; missing seeds are reported as not evaluated
(preregistration amendment 4)."""

import json
import sys

d = json.load(open(sys.argv[1]))
per = {int(k): v for k, v in d["per_seed"].items()}
lines = []
for s in (1, 2, 3):
    if s not in per:
        lines.append(f"- Seed {s}: not evaluated (final evaluation stopped at 06:10 UTC under amendment 4 "
                     f"before it wrote `results/main/B_h2_s{s}.json`).")
        continue
    r = per[s]
    lo, hi = r["ci95"]
    lines.append(f"- Seed {s}: score {r['score']:.3f}, 95% CI [{lo:.3f}, {hi:.3f}]; wins {100*r['win']:.1f}%, "
                 f"draws {100*r['draw']:.1f}%, losses {100*r['loss']:.1f}%; solver fallbacks "
                 f"{r['solver_fallbacks_a']} (DQN side) and {r['solver_fallbacks_b']} (SimpleAgent side) "
                 f"(`results/main/B_h2_s{s}.json`).")
v = d["verdict"]
if v == "incomplete":
    head = (f"Only seeds {d['seeds_present']} finished their final evaluation, so the preregistered decision "
            "rule (which needs all three seeds) could not be applied. The per-seed results that exist:")
else:
    head = (f"Preregistered verdict: **{v}** (mean score over the three seeds {d['mean_score_over_seeds']:.3f}; "
            "rule: supported if every seed's CI lower bound > 0.5, rejected if every upper bound < 0.5). "
            "DQN midgame + exact endgame against SimpleAgent midgame + exact endgame, 2000 deals "
            "(seeds 100000-101999) with seats swapped, 4000 games per seed:")
print(head)
print()
print("\n".join(lines))
