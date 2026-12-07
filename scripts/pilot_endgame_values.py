"""Pilot: at the moment the talon is exhausted, solve the endgame exactly and compare
with the result the agents actually reach.

Usage: python scripts/pilot_endgame_values.py AGENT_A AGENT_B N_DEALS OUT_CSV [SEED0]
Each deal is played once with A in seat 0. Rows: seed, first_attacker, value_for_p0 at
talon exhaustion (-1/0/1, or 'timeout'), final winner, game ended before talon empty,
solver nodes, attacker at exhaustion.
"""

import csv
import sys

from engine.endgame import Solver, state_from_game
from engine.fast_game_state import DRAW, FastGame
from evaluation.evaluate import make_agent
from training.env import apply_action

a, b, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
seed0 = int(sys.argv[5]) if len(sys.argv) > 5 else 0
agents = [make_agent(a), make_agent(b)]
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["seed", "first_attacker", "value_p0", "winner", "ended_early", "nodes",
                "attacker_at_exhaustion", "h0", "h1"])
    for seed in range(seed0, seed0 + n):
        g = FastGame(seed=seed)
        fa = g.state.attacker_id
        for i, ag in enumerate(agents):
            ag.reset(seed * 2 + i)
        value, nodes, att, sizes = "", 0, "", ("", "")
        solved = False
        while not g.state.done:
            if not g.state.deck and not solved:
                solved = True
                sv = Solver(g.state.trump_suit, node_limit=3_000_000)
                st = state_from_game(g.state)
                att = g.state.attacker_id
                sizes = (st[0].bit_count(), st[1].bit_count())
                try:
                    value = sv.value(st)
                except TimeoutError:
                    value = "timeout"
                nodes = sv.nodes
            p = g.state.current_player
            apply_action(g, agents[p].act(g, p))
        win = "draw" if g.state.winner == DRAW else g.state.winner
        w.writerow([seed, fa, value, win, int(not solved), nodes, att, *sizes])
