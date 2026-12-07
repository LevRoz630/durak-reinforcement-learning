"""Summarise a CSV from pilot_endgame_values.py. Usage: python scripts/analyze_endgame_values.py CSV [OUT_JSON]"""

import csv
import json
import math
import sys

rows = list(csv.DictReader(open(sys.argv[1])))
n = len(rows)
early = [r for r in rows if r["ended_early"] == "1"]
reached = [r for r in rows if r["ended_early"] == "0"]
solved = [r for r in reached if r["value_p0"] != "timeout"]


def res(r):
    return 0 if r["winner"] == "draw" else (1 if r["winner"] == "0" else -1)


def ci(k, m):
    p = k / m
    return [round(p - 1.96 * math.sqrt(p * (1 - p) / m), 4), round(p + 1.96 * math.sqrt(p * (1 - p) / m), 4)]


vals = [int(r["value_p0"]) for r in solved]
# value from the point of view of the player attacking at exhaustion
att_view = [int(r["value_p0"]) * (1 if r["attacker_at_exhaustion"] == "0" else -1) for r in solved]
same = sum(int(r["value_p0"]) == res(r) for r in solved)
# actual result better for p0 than theory, and worse
better0 = sum(res(r) > int(r["value_p0"]) for r in solved)
worse0 = sum(res(r) < int(r["value_p0"]) for r in solved)
nodes = sorted(int(r["nodes"]) for r in solved)
out = {
    "deals": n,
    "ended_before_talon_empty": len(early),
    "reached_talon_empty": len(reached),
    "solver_timeouts": len(reached) - len(solved),
    "value_dist_p0": {"win": vals.count(1), "draw": vals.count(0), "loss": vals.count(-1)},
    "value_dist_attacker_at_exhaustion": {"win": att_view.count(1), "draw": att_view.count(0),
                                          "loss": att_view.count(-1)},
    "actual_equals_perfect_play_value": same,
    "frac_actual_equals_value": round(same / len(solved), 4),
    "frac_actual_equals_value_ci95": ci(same, len(solved)),
    "actual_better_for_p0_than_value": better0,
    "actual_worse_for_p0_than_value": worse0,
    "draw_value_frac": round(vals.count(0) / len(solved), 4),
    "nodes_median": nodes[len(nodes) // 2],
    "nodes_p95": nodes[int(0.95 * len(nodes))],
    "nodes_max": nodes[-1],
}
print(json.dumps(out, indent=1))
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], "w"), indent=1)
