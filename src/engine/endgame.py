"""Exact solver for 2-player Durak endgames (talon empty).

Once the talon is empty, each player knows the opponent's hand exactly (every card not
in one's own hand, the discard pile or on the table), so the rest of the game is a
deterministic perfect-information game. This module solves it by memoised minimax over
values in {-1, 0, +1} (loss, draw, win for player 0), with a cut-off as soon as the
player to move finds a forced win.

The successor function mirrors src/engine/fast_game_state.py for an empty talon; the
test `test/test_endgame.py` checks it against the engine on random positions.

State tuple: (h0, h1, atk, dfn, phase, attacker, cap, open_card)
    h0, h1     hand bitmasks
    atk, dfn   attack / defence cards on the table this bout
    phase      0 ATTACK, 1 DEFEND, 2 PICKUP
    attacker   attacker id (defender = 1 - attacker)
    cap        bout cap (max attack cards this bout)
    open_card  the uncovered attack card in DEFEND phase, else -1
"""

from engine.fast_game_state import BEATERS, DRAW, PHASE_ATTACK, PHASE_DEFEND, RANK_MASK

STOP = 36
PICK_UP = 37



def _bits(m: int):
    while m:
        low = m & -m
        yield low.bit_length() - 1
        m ^= low


def _rank_cover(m: int) -> int:
    """Mask of all cards whose rank appears in m."""
    out = 0
    for r in range(9):
        if m & RANK_MASK[r]:
            out |= RANK_MASK[r]
    return out


class Solver:
    def __init__(self, trump: int, node_limit: int = 2_000_000):
        self.trump = trump
        self.beaters = BEATERS[trump]
        self.memo: dict = {}
        self.nodes = 0
        self.node_limit = node_limit
        # move ordering: non-trumps before trumps, low before high
        self.order_key = [((c // 9) == trump, c % 9) for c in range(36)]
        self.order = sorted(range(36), key=lambda c: (self.order_key[c], c))

    # ----------------------------------------------------------------- transitions
    def _end_bout(self, h, att, defended, table):
        """Returns ('terminal', value) or ('state', state_tuple)."""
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
        cap = min(6, h[d].bit_count())
        return ("state", (h[0], h[1], 0, 0, PHASE_ATTACK, att, cap, -1))

    def moves(self, s):
        """List of (action, result) where result is ('terminal', v) or ('state', s')."""
        return list(self._children(s))

    def _ordered(self, m: int):
        for c in self.order:
            if (m >> c) & 1:
                yield c

    def _children(self, s):
        """Lazily yield (action, result) in move-ordering order."""
        h0, h1, atk, dfn, phase, att, cap, open_card = s
        h = (h0, h1)
        d = 1 - att
        if phase == PHASE_DEFEND:
            for c in self._ordered(h[d] & self.beaters[open_card]):
                nh = [h0, h1]
                nh[d] &= ~(1 << c)
                ndfn = dfn | (1 << c)
                if nh[att] == 0 or nh[d] == 0:
                    yield ((c, self._end_bout(nh, att, True, atk | ndfn)))
                else:
                    yield ((c, ("state", (nh[0], nh[1], atk, ndfn, PHASE_ATTACK, att, cap, -1))))
            # pick up
            throw = 0 if atk.bit_count() >= cap else h[att] & _rank_cover(atk | dfn)
            if throw:
                yield ((PICK_UP, ("state", (h0, h1, atk, dfn, 2, att, cap, -1))))
            else:
                yield ((PICK_UP, self._end_bout(h, att, False, atk | dfn)))
            return
        if phase == PHASE_ATTACK and atk == 0:
            cand = h[att]
        else:
            cand = 0 if atk.bit_count() >= cap else h[att] & _rank_cover(atk | dfn)
        for c in self._ordered(cand):
            nh = [h0, h1]
            nh[att] &= ~(1 << c)
            natk = atk | (1 << c)
            if phase == 2:
                if natk.bit_count() >= cap or not (nh[att] & _rank_cover(natk | dfn)):
                    # nothing more can be added: the bout ends (engine requires an
                    # explicit stop; equivalent since stop is then the only move)
                    yield ((c, self._end_bout(nh, att, False, natk | dfn)))
                else:
                    yield ((c, ("state", (nh[0], nh[1], natk, dfn, 2, att, cap, -1))))
            else:
                yield ((c, ("state", (nh[0], nh[1], natk, dfn, PHASE_DEFEND, att, cap, c))))
        if atk:
            yield ((STOP, self._end_bout(h, att, phase == PHASE_ATTACK, atk | dfn)))

    # ----------------------------------------------------------------- search
    def value(self, s) -> int:
        """Game value for player 0 under perfect play: +1 win, 0 draw, -1 loss."""
        v = self.memo.get(s)
        if v is not None:
            return v
        self.nodes += 1
        if self.nodes > self.node_limit:
            raise TimeoutError("node limit")
        h0, h1, atk, dfn, phase, att, cap, open_card = s
        mover = (1 - att) if phase == PHASE_DEFEND else att
        sign = 1 if mover == 0 else -1
        best = -2
        for _, (kind, x) in self._children(s):
            v = x if kind == "terminal" else self.value(x)
            v *= sign
            if v > best:
                best = v
                if best == 1:
                    break
        best *= sign
        self.memo[s] = best
        return best

    def best_actions(self, s) -> tuple[int, list[int]]:
        """(value for player 0, list of optimal actions for the mover)."""
        h0, h1, atk, dfn, phase, att, cap, open_card = s
        mover = (1 - att) if phase == PHASE_DEFEND else att
        sign = 1 if mover == 0 else -1
        vals = []
        for a, (kind, x) in self.moves(s):
            v = x if kind == "terminal" else self.value(x)
            vals.append((a, v * sign))
        best = max(v for _, v in vals)
        return best * sign, [a for a, v in vals if v == best]


def state_from_game(gs) -> tuple:
    """Convert an engine FastGameState (talon empty) to a solver state."""
    if gs.deck:
        raise ValueError("talon not empty")
    open_card = -1
    if gs.phase == PHASE_DEFEND:
        unc = gs.uncovered_atk
        open_card = unc.bit_length() - 1
    return (gs.hands[0], gs.hands[1], gs.table_atk, gs.table_def, gs.phase,
            gs.attacker_id, gs.bout_cap, open_card)


def value_to_winner(v: int) -> int:
    return 0 if v == 1 else 1 if v == -1 else DRAW
