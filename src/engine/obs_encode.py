"""Observation encoding for RL agents (one player's view, public info + own hand).

Observation vector layout (OBS_DIM = 229 float32):
    [0:36]    own hand
    [36:72]   opponent cards known to us (cards they picked up, or the face-up trump
              they drew, and have not played since)
    [72:108]  table attack cards
    [108:144] table defence cards
    [144:180] discard pile
    [180:216] face-up trump card (public for the whole game)
    [216:220] trump suit
    [220]     opponent hand size / 6
    [221]     own hand size / 6
    [222]     cards left in the talon / 24
    [223:226] phase one-hot (ATTACK, DEFEND, PICKUP)
    [226]     1 if we are the attacker
    [227]     attack cards still allowed this bout / 6
    [228]     1 if a defence has succeeded already this game

The action space (38 flat indices) is defined in engine/fast_game_state.py:
    0-35   play card with that card id (lead / throw in / add after pick-up / beat)
    36     stop (end bout after a defence, or finish adding cards after a pick-up)
    37     pick up
"""

import numpy as np

from engine.fast_game_state import FastGameState

OBS_DIM = 229


def _unpack(mask: int) -> np.ndarray:
    return np.unpackbits(
        np.frombuffer(mask.to_bytes(5, "little"), dtype=np.uint8), bitorder="little"
    )[:36]


def encode_observation(s: FastGameState, player: int) -> np.ndarray:
    """Observation of state s from player's point of view."""
    opp = 1 - player
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[0:36] = _unpack(s.hands[player])
    obs[36:72] = _unpack(s.known[opp])
    obs[72:108] = _unpack(s.table_atk)
    obs[108:144] = _unpack(s.table_def)
    obs[144:180] = _unpack(s.discard)
    obs[180 + s.trump_card] = 1.0
    obs[216 + s.trump_suit] = 1.0
    obs[220] = s.hands[opp].bit_count() / 6.0
    obs[221] = s.hands[player].bit_count() / 6.0
    obs[222] = len(s.deck) / 24.0
    obs[223 + s.phase] = 1.0
    obs[226] = 1.0 if s.attacker_id == player else 0.0
    obs[227] = (s.bout_cap - s.table_atk.bit_count()) / 6.0
    obs[228] = float(s.first_defense_completed)
    return obs
