"""Baseline agents. Interface: agent.reset(seed) before each game, then
agent.act(game, player) -> flat action index (0-37)."""

import numpy as np

from engine.endgame import Solver, moves, state_from_game
from engine.endgame_nb import FastSolver
from engine.fast_game_state import PICK_UP, RANK, STOP, SUIT, FastGame


class RandomAgent:
    name = "random"

    def __init__(self, seed: int = 0):
        self.reset(seed)

    def reset(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, game: FastGame, player: int) -> int:
        legal = np.flatnonzero(game.legal_mask())
        return int(legal[self.rng.integers(len(legal))])


class SimpleAgent:
    """Stanford CS229 report baseline: play the lowest-valued legal card, non-trumps
    before trumps (key: is_trump, rank). Only when no card can be played does it stop
    (attacker) or pick up (defender). This means it always throws in when it can,
    always beats when it can, and always adds cards after a pick-up when it can."""

    name = "simple"

    def reset(self, seed: int) -> None:
        pass

    def act(self, game: FastGame, player: int) -> int:
        mask = game.legal_mask()
        trump = game.state.trump_suit
        cards = np.flatnonzero(mask[:36])
        if len(cards):
            return int(min(cards, key=lambda c: (SUIT[c] == trump, RANK[c], SUIT[c])))
        return STOP if mask[STOP] else PICK_UP


class EndgameSolverAgent:
    """Wraps a base agent; once the talon is empty, plays an optimal move from the exact
    endgame solver (ties broken by the base agent's preference, falling back to the base
    agent if the solver exceeds its node budget; fallbacks are counted in `timeouts`).

    fast=False: Python solver, budget per move, memo kept for the game.
    fast=True: numba solver (engine/endgame_nb.py), budget per solved position."""

    def __init__(self, base, node_limit: int = 200_000, fast: bool = False):
        self.base = base
        self.node_limit = node_limit
        self.fast = fast
        self.name = f"{base.name}+eg"
        self.solver = None
        self.timeouts = 0

    def reset(self, seed: int) -> None:
        self.base.reset(seed)
        self.solver = None

    def act(self, game: FastGame, player: int) -> int:
        s = game.state
        pref = self.base.act(game, player)
        if s.deck:
            return pref
        if self.solver is None or self.solver.trump != s.trump_suit:
            self.solver = (FastSolver if self.fast else Solver)(s.trump_suit, self.node_limit)
        self.solver.nodes = 0
        st = state_from_game(s)
        try:
            v = self.solver.value(st)
            results = dict(moves(st, s.trump_suit))
            for a in [pref] + [a for a in results if a != pref]:
                kind, x = results[a]
                if (x if kind == "terminal" else self.solver.value(x)) == v:
                    return int(a)
        except TimeoutError:
            pass
        self.timeouts += 1
        if not self.fast:
            self.solver.memo.clear()
        return pref
