"""Baseline agents. Interface: agent.act(game, player) -> flat action index (0-37)."""

import numpy as np

from engine.fast_game_state import RANK, SUIT, FastGame
from engine.obs_encode import PICK_UP, STOP


class RandomAgent:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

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
    agent if the solver exceeds its node budget)."""

    def __init__(self, base, node_limit: int = 200_000, fast: bool = False):
        self.base = base
        self.node_limit = node_limit
        self.name = f"{getattr(base, 'name', 'base')}+eg"
        self.solver = None
        self.timeouts = 0
        self.fast = fast  # use the numba solver (engine/endgame_nb.py)

    def reset(self, seed: int) -> None:
        self.base.reset(seed)
        self.solver = None

    def act(self, game: FastGame, player: int) -> int:
        from engine.endgame import Solver, state_from_game

        s = game.state
        if s.deck:
            return self.base.act(game, player)
        if self.solver is None or self.solver.trump != s.trump_suit:
            if self.fast:
                from engine.endgame_nb import FastSolver

                self.solver = FastSolver(s.trump_suit, self.node_limit)
            else:
                self.solver = Solver(s.trump_suit, self.node_limit)
        self.solver.nodes = 0
        st = state_from_game(s)
        pref = self.base.act(game, player)
        try:
            v = self.solver.value(st)
            sign = 1 if player == 0 else -1
            moves = dict(self.solver.moves(st))
            order = [pref] + [a for a in moves if a != pref]
            for a in order:
                kind, x = moves[a]
                cv = x if kind == "terminal" else self.solver.value(x)
                if cv * sign == v * sign:
                    return int(a)
        except TimeoutError:
            pass
        self.timeouts += 1
        if not self.fast:
            self.solver.memo.clear()
        return pref
