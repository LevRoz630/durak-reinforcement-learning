"""Seat-swapped evaluation harness.

Every deal (seed) is played twice: agent A as player 0 and as player 1, so that deal
luck and seat advantage cancel within a pair. Score per game: win 1, draw 0.5, loss 0.
The 95% CI is over the N per-deal pair means (normal approximation), which respects
the pairing. Win/draw/loss rates are also reported.

Usage: python -m evaluation.evaluate AGENT_A AGENT_B N_DEALS [SEED0] [OUT_JSON]
Agent specs: random | simple | dqn:<path to .pt>, any of them with suffix +eg (Python solver, 200k-node budget per move) or +egfast (numba solver, 2M-node budget)
"""

import json
import math
import sys

import numpy as np

from engine.fast_game_state import DRAW, FastGame
from evaluation.agents import RandomAgent, SimpleAgent
from training.env import apply_action


def make_agent(spec: str):
    if spec.endswith("+egfast"):
        from evaluation.agents import EndgameSolverAgent

        return EndgameSolverAgent(make_agent(spec[:-7]), node_limit=2_000_000, fast=True)
    if spec.endswith("+eg"):
        from evaluation.agents import EndgameSolverAgent

        return EndgameSolverAgent(make_agent(spec[:-3]))
    if spec == "random":
        return RandomAgent()
    if spec == "simple":
        return SimpleAgent()
    if spec.startswith("dqn:"):
        from training.dqn_agent import GreedyDQNPolicy

        return GreedyDQNPolicy.load(spec[4:])
    raise ValueError(spec)


def play(game_seed: int, agents: list, agent_seed: int, info: dict | None = None) -> int:
    """Play one game; agents[p] plays seat p. Returns winner (0, 1 or DRAW).
    If info is given, info['first_attacker'] is set."""
    g = FastGame(seed=game_seed)
    if info is not None:
        info["first_attacker"] = g.state.attacker_id
    for i, a in enumerate(agents):
        a.reset(agent_seed * 2 + i)
    while not g.state.done:
        p = g.state.current_player
        apply_action(g, agents[p].act(g, p))
    return g.state.winner


def evaluate(a, b, n_deals: int, seed0: int = 0) -> dict:
    pair_scores = np.empty(n_deals)
    wins = draws = losses = 0
    seat0_wins = 0  # wins by whoever sat in seat 0 (seat bias diagnostic)
    fa_wins = fa_draws = 0  # results of the first attacker (lowest trump)
    for k in range(n_deals):
        seed = seed0 + k
        s = 0.0
        for a_seat in (0, 1):
            agents = [a, b] if a_seat == 0 else [b, a]
            info: dict = {}
            w = play(seed, agents, seed * 2 + a_seat, info)
            fa_wins += w == info["first_attacker"]
            fa_draws += w == DRAW
            if w == DRAW:
                draws += 1
                s += 0.5
            elif w == a_seat:
                wins += 1
                s += 1.0
            else:
                losses += 1
            seat0_wins += w == 0
        pair_scores[k] = s / 2
    n_games = 2 * n_deals
    mean = float(pair_scores.mean())
    half = 1.96 * float(pair_scores.std(ddof=1)) / math.sqrt(n_deals) if n_deals > 1 else float("nan")
    return {
        "n_deals": n_deals,
        "n_games": n_games,
        "seed0": seed0,
        "score": mean,
        "score_ci95": [mean - half, mean + half],
        "win_rate": wins / n_games,
        "draw_rate": draws / n_games,
        "loss_rate": losses / n_games,
        "seat0_win_rate": seat0_wins / n_games,
        "first_attacker_win_rate": fa_wins / n_games,
        "first_attacker_draw_rate": fa_draws / n_games,
    }


if __name__ == "__main__":
    sa, sb, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    seed0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    A, B = make_agent(sa), make_agent(sb)
    res = {"agent_a": sa, "agent_b": sb, **evaluate(A, B, n, seed0)}
    res["solver_fallbacks_a"] = getattr(A, "timeouts", None)
    res["solver_fallbacks_b"] = getattr(B, "timeouts", None)
    print(json.dumps(res))
    if len(sys.argv) > 5:
        json.dump(res, open(sys.argv[5], "w"), indent=1)
