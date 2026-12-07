"""Figures for findings.md from committed results files. Missing inputs are skipped.
Usage: python scripts/make_figures.py   (writes results/figures/*.png)"""

import csv
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = "results/figures"
os.makedirs(OUT, exist_ok=True)


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


# 1. Scores against SimpleAgent (seat-swapped harness)
bars = [
    ("random vs simple", "results/baselines/random_vs_simple.json"),
    *[(f"DQN full game s{s} vs simple", f"results/dqn_baseline/dqn_simple_s{s}_best_vs_simple.json") for s in range(3)],
    ("simple+eg vs simple (A1)", "results/main/A1_simple_eg_vs_simple.json"),
    *[(f"DQN midgame s{s}+eg vs simple+eg (B)", f"results/main/B_h2_s{s}.json") for s in (1, 2, 3)],
]
rows = [(lab, load(p)) for lab, p in bars]
rows = [(lab, d) for lab, d in rows if d]
if rows:
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(rows) + 1))
    for i, (lab, d) in enumerate(rows):
        lo, hi = d["score_ci95"]
        ax.errorbar(d["score"], i, xerr=[[d["score"] - lo], [hi - d["score"]]], fmt="o", color="#3b6ea5", capsize=3)
    ax.axvline(0.5, color="#999", lw=1, ls="--")
    ax.set_yticks(range(len(rows)), [lab for lab, _ in rows])
    ax.set_xlabel("score (win 1, draw 0.5), 95% CI")
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(f"{OUT}/scores.png", dpi=150)

# 2. A2: perfect-play value at talon exhaustion vs realised result (player 0 view)
p = "results/main/A2_values.csv"
if os.path.exists(p):
    rs = [r for r in csv.DictReader(open(p)) if r["ended_early"] == "0" and r["value_p0"] != "timeout"]
    lab = {"1": "win", "0": "draw", "-1": "loss"}
    res = {"0": "win", "1": "loss", "draw": "draw"}
    cats = ["win", "draw", "loss"]
    m = [[0] * 3 for _ in range(3)]
    for r in rs:
        m[cats.index(lab[r["value_p0"]])][cats.index(res[r["winner"]])] += 1
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(m, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, m[i][j], ha="center", va="center")
    ax.set_xticks(range(3), cats)
    ax.set_yticks(range(3), cats)
    ax.set_xlabel("realised result (simple vs simple)")
    ax.set_ylabel("perfect-play value at exhaustion")
    fig.tight_layout()
    fig.savefig(f"{OUT}/A2_value_vs_result.png", dpi=150)

# 3. Training curves (in-training eval, seeds >= 10^6)
fig, ax = plt.subplots(figsize=(6, 3.5))
any_curve = False
for f in sorted(glob.glob("results/main/h2_s*_train_log.csv")) + sorted(glob.glob("results/dqn_baseline/dqn_simple_s*_train_log.csv")):
    rs = list(csv.DictReader(open(f)))
    if rs:
        any_curve = True
        ax.plot([int(r["episode"]) for r in rs], [float(r["score_vs_simple"]) for r in rs],
                label=os.path.basename(f).replace("_train_log.csv", ""))
if any_curve:
    ax.axhline(0.5, color="#999", lw=1, ls="--")
    ax.set_xlabel("training episodes")
    ax.set_ylabel("score vs simple(+eg), 200 deals")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{OUT}/training_curves.png", dpi=150)
print("figures written to", OUT)
