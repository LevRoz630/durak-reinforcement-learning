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
