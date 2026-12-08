"""Exact solver for 2-player Durak endgames (talon empty).

Once the talon is empty, each player knows the opponent's hand exactly (every card not
in one's own hand, the discard pile or on the table), so the rest of the game is a
deterministic perfect-information game. This module solves it by memoised minimax over
values in {-1, 0, +1} (loss, draw, win for player 0), with a cut-off as soon as the
player to move finds a forced win.

The successor function `moves` mirrors src/engine/fast_game_state.py for an empty
talon; `test/test_endgame.py` checks it against the engine on random positions.
`engine/endgame_nb.py` is a numba port of `Solver.value` with the same move ordering.

State tuple: (h0, h1, atk, dfn, phase, attacker, cap, open_card)
    h0, h1     hand bitmasks
    atk, dfn   attack / defence cards on the table this bout
    phase      0 ATTACK, 1 DEFEND, 2 PICKUP
    attacker   attacker id (defender = 1 - attacker)
    cap        bout cap (max attack cards this bout)
    open_card  the uncovered attack card in DEFEND phase, else -1
"""

from engine.fast_game_state import (
    BEATERS,
    MAX_BOUT_CARDS,
    PHASE_ATTACK,
    PHASE_DEFEND,
    PHASE_PICKUP,
    PICK_UP,
    STOP,
    rank_cover,
)

# ORDER[trump] = card ids in move-ordering order: non-trumps before trumps, low before high.
ORDER = [sorted(range(36), key=lambda c: ((c // 9) == t, c % 9, c)) for t in range(4)]


def _end_bout(h, att, defended, table):
    """Result of a finished bout: ('terminal', value) or ('state', state_tuple)."""
    h = list(h)
    d = 1 - att
    if not defended:
        h[d] |= table
    a_out, d_out = h[att] == 0, h[d] == 0
    if a_out and d_out:
        return ("terminal", 0)
    if a_out:
        return ("terminal", 1 if att == 0 else -1)
    if d_out:
        return ("terminal", 1 if d == 0 else -1)
    if defended:
        att, d = d, att
    cap = min(MAX_BOUT_CARDS, h[d].bit_count())
    return ("state", (h[0], h[1], 0, 0, PHASE_ATTACK, att, cap, -1))


def _throwable(hand, atk, dfn, cap):
    return 0 if atk.bit_count() >= cap else hand & rank_cover(atk | dfn)


def moves(s, trump):
    """Lazily yield (action, result) in move-ordering order, where result is
    ('terminal', value for player 0) or ('state', successor state)."""
    h0, h1, atk, dfn, phase, att, cap, open_card = s
    h = (h0, h1)
    d = 1 - att
    if phase == PHASE_DEFEND:
        cand = h[d] & BEATERS[trump][open_card]
        for c in ORDER[trump]:
            if (cand >> c) & 1:
                nh = [h0, h1]
                nh[d] &= ~(1 << c)
                ndfn = dfn | (1 << c)
                if nh[att] == 0 or nh[d] == 0:
                    yield c, _end_bout(nh, att, True, atk | ndfn)
                else:
                    yield c, ("state", (nh[0], nh[1], atk, ndfn, PHASE_ATTACK, att, cap, -1))
        if _throwable(h[att], atk, dfn, cap):
            yield PICK_UP, ("state", (h0, h1, atk, dfn, PHASE_PICKUP, att, cap, -1))
        else:
            yield PICK_UP, _end_bout(h, att, False, atk | dfn)
        return
    cand = h[att] if phase == PHASE_ATTACK and atk == 0 else _throwable(h[att], atk, dfn, cap)
    for c in ORDER[trump]:
        if (cand >> c) & 1:
            nh = [h0, h1]
            nh[att] &= ~(1 << c)
            natk = atk | (1 << c)
            if phase == PHASE_ATTACK:
                yield c, ("state", (nh[0], nh[1], natk, dfn, PHASE_DEFEND, att, cap, c))
            elif _throwable(nh[att], natk, dfn, cap):
                yield c, ("state", (nh[0], nh[1], natk, dfn, PHASE_PICKUP, att, cap, -1))
            else:
                # nothing more can be added: the bout ends (engine requires an
                # explicit stop; equivalent since stop is then the only move)
                yield c, _end_bout(nh, att, False, natk | dfn)
    if atk:
        yield STOP, _end_bout(h, att, phase == PHASE_ATTACK, atk | dfn)


def _mover_sign(s) -> int:
    """+1 if player 0 is to move in state s, else -1."""
    mover = (1 - s[5]) if s[4] == PHASE_DEFEND else s[5]
    return 1 if mover == 0 else -1


class Solver:
    def __init__(self, trump: int, node_limit: int = 2_000_000):
        self.trump = trump
        self.memo: dict = {}
        self.nodes = 0
        self.node_limit = node_limit

    def value(self, s) -> int:
        """Game value for player 0 under perfect play: +1 win, 0 draw, -1 loss.
        Raises TimeoutError once more than node_limit states have been expanded
        (self.nodes accumulates across calls until the caller resets it)."""
        v = self.memo.get(s)
        if v is not None:
            return v
        self.nodes += 1
        if self.nodes > self.node_limit:
            raise TimeoutError("node limit")
        sign = _mover_sign(s)
        best = -2
        for _, (kind, x) in moves(s, self.trump):
            v = sign * (x if kind == "terminal" else self.value(x))
            if v > best:
                best = v
                if best == 1:
                    break
        best *= sign
        self.memo[s] = best
        return best

    def best_actions(self, s) -> tuple[int, list[int]]:
        """(value for player 0, list of optimal actions for the mover)."""
        sign = _mover_sign(s)
        vals = [(a, sign * (x if kind == "terminal" else self.value(x)))
                for a, (kind, x) in list(moves(s, self.trump))]
        best = max(v for _, v in vals)
        return best * sign, [a for a, v in vals if v == best]


def state_from_game(gs) -> tuple:
    """Convert an engine FastGameState (talon empty) to a solver state."""
    if gs.deck:
        raise ValueError("talon not empty")
    open_card = gs.uncovered_atk.bit_length() - 1 if gs.phase == PHASE_DEFEND else -1
    return (gs.hands[0], gs.hands[1], gs.table_atk, gs.table_def, gs.phase,
            gs.attacker_id, gs.bout_cap, open_card)
