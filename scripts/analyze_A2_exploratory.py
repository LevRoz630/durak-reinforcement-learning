"""EXPLORATORY (not preregistered) breakdown of A2: flip rate and attacker value
by hand sizes at talon exhaustion.
Usage: python scripts/analyze_A2_exploratory.py results/main/A2_values.csv results/main/A2_exploratory.json
Also writes results/figures/A2_by_cards.png."""

import csv
import json
import math
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def wilson(k, n):
    if n == 0:
        return [None, None]
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


src, out = sys.argv[1], sys.argv[2]
rows = [r for r in csv.DictReader(open(src)) if r["ended_early"] == "0" and r["value_p0"] != "timeout"]
res_p0 = {"0": 1, "1": -1, "draw": 0}  # winner column -> result for player 0


def bucket_total(n):
    return "<=8" if n <= 8 else "9-11" if n <= 11 else "12-14" if n <= 14 else ">=15"


def bucket_diff(d):
    return "<=-3" if d <= -3 else ">=3" if d >= 3 else str(d)


by_total = defaultdict(lambda: [0, 0])  # flips, n
by_diff = defaultdict(lambda: [0, 0, 0])  # attacker wins, draws, n
for r in rows:
    v, a = int(r["value_p0"]), res_p0[r["winner"]]
    h0, h1 = int(r["h0"]), int(r["h1"])
    t = bucket_total(h0 + h1)
    by_total[t][0] += v != a
    by_total[t][1] += 1
    att = int(r["attacker_at_exhaustion"])
    v_att = v if att == 0 else -v
    d = (h0 - h1) if att == 0 else (h1 - h0)  # attacker hand minus defender hand
    b = bucket_diff(d)
    by_diff[b][0] += v_att == 1
    by_diff[b][1] += v_att == 0
    by_diff[b][2] += 1

order_t = ["<=8", "9-11", "12-14", ">=15"]
order_d = ["<=-3", "-2", "-1", "0", "1", "2", ">=3"]
summary = {
    "label": "EXPLORATORY, not preregistered",
    "source": src,
    "n_solved": len(rows),
    "flip_rate_by_total_cards": {
        k: {"n": by_total[k][1], "flips": by_total[k][0],
            "rate": round(by_total[k][0] / by_total[k][1], 4) if by_total[k][1] else None,
            "ci95": wilson(*by_total[k])} for k in order_t},
    "attacker_value_by_hand_diff": {
        k: {"n": by_diff[k][2], "forced_win": by_diff[k][0], "forced_draw": by_diff[k][1],
            "win_rate": round(by_diff[k][0] / by_diff[k][2], 4) if by_diff[k][2] else None,
            "win_ci95": wilson(by_diff[k][0], by_diff[k][2])} for k in order_d},
}
json.dump(summary, open(out, "w"), indent=1)
print(json.dumps(summary, indent=1))

fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, order, key, val, xl, yl in (
    (axs[0], order_t, "flip_rate_by_total_cards", "rate", "cards in both hands at exhaustion",
     "flip rate (simple vs simple)"),
    (axs[1], order_d, "attacker_value_by_hand_diff", "win_rate", "attacker hand minus defender hand",
     "attacker forced-win fraction"),
):
    d = summary[key]
    xs = [k for k in order if d[k]["n"]]
    ys = [d[k][val] for k in xs]
    ci = [d[k]["ci95"] if "ci95" in d[k] else d[k]["win_ci95"] for k in xs]
    ax.errorbar(range(len(xs)), ys, yerr=[[y - c[0] for y, c in zip(ys, ci)], [c[1] - y for y, c in zip(ys, ci)]],
                fmt="o", color="#3b6ea5", capsize=3)
    ax.set_xticks(range(len(xs)), xs)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_ylim(0, 1)
fig.suptitle("A2 exploratory breakdown (5000 deals, 95% Wilson CIs)", fontsize=9)
fig.tight_layout()
fig.savefig("results/figures/A2_by_cards.png", dpi=150)
