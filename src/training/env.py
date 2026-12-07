"""Thin RL environment layer over FastGame.

Action index encoding:
    0-35  play card with that card id
    36    stop
    37    pick up
"""

import numpy as np

from engine.fast_game_state import PHASE_ATTACK, PHASE_PICKUP, FastGame, FastGameState
from engine.obs_encode import PICK_UP, STOP, encode_observation


def current_player(state: FastGameState) -> int:
    """Return the player id whose turn it is."""
    return state.current_player


def get_obs(state: FastGameState, agent_id: int) -> np.ndarray:
    return encode_observation(state, agent_id)


def get_mask(game: FastGame) -> np.ndarray:
    """Legal action mask bool[38] for the current player."""
    return game.legal_mask()


def apply_action(game: FastGame, action_idx: int) -> None:
    """Apply a flat action index to the game."""
    s = game.state
    if action_idx == PICK_UP:
        game.pick_up()
    elif action_idx == STOP:
        game.stop()
    elif s.phase in (PHASE_ATTACK, PHASE_PICKUP):
        if s.table_atk:
            game.throw_in(action_idx)
        else:
            game.attack(action_idx)
    else:
        atk = s.uncovered_atk
        # One card at a time: exactly one uncovered attack card in DEFEND phase.
        game.defend(atk.bit_length() - 1, action_idx)
