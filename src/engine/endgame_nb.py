"""EXPERIMENTAL, not used: gives the same values but is no faster than the Python
solver (numba typed.Dict with tuple keys is slow; cache=True segfaults on the recursive
function). Numba version of the exact endgame solver (same algorithm as engine/endgame.py:
memoised minimax over {-1, 0, +1} for player 0, cut-off when the mover finds a win,
same move ordering). Checked against the Python solver in test/test_endgame.py.
"""

import numpy as np
from numba import njit, types
from numba.typed import Dict

from engine.fast_game_state import BEATERS, RANK_MASK

KEY = types.UniTuple(types.int64, 8)

_BEATERS = np.array(BEATERS, dtype=np.int64)  # [trump][atk]
_RANK_MASK = np.array(RANK_MASK, dtype=np.int64)


def _orders():
    out = np.zeros((4, 36), dtype=np.int64)
    for t in range(4):
        out[t] = sorted(range(36), key=lambda c: ((c // 9) == t, c % 9, c))
    return out


_ORDER = _orders()


@njit
def _popcount(x):
    c = 0
    while x:
        x &= x - 1
        c += 1
    return c


@njit
def _rank_cover(m, rank_mask):
    out = 0
    for r in range(9):
        if m & rank_mask[r]:
            out |= rank_mask[r]
    return out


@njit
def _end_bout(h0, h1, att, defended, table):
    """Returns (terminal, value, h0, h1, att, cap)."""
    if not defended:
        if att == 0:
            h1 |= table
        else:
            h0 |= table
    ha = h0 if att == 0 else h1
    hd = h1 if att == 0 else h0
    a_out = ha == 0
    d_out = hd == 0
    if a_out and d_out:
        return 1, 0, h0, h1, att, 0
    if a_out:
        return 1, (1 if att == 0 else -1), h0, h1, att, 0
    if d_out:
        return 1, (1 if att == 1 else -1), h0, h1, att, 0
    if defended:
        att = 1 - att
    hd = h1 if att == 0 else h0
    cap = min(6, _popcount(hd))
    return 0, 0, h0, h1, att, cap


@njit
def _value(h0, h1, atk, dfn, phase, att, cap, open_card, beaters, rank_mask, order, memo, counter, limit):
    key = (h0, h1, atk, dfn, phase, att, cap, open_card)
    if key in memo:
        return memo[key]
    counter[0] += 1
    if counter[0] > limit:
        return -9  # budget exceeded (propagated)
    d = 1 - att
    mover = d if phase == 1 else att
    sign = 1 if mover == 0 else -1
    best = -2
    ha = h0 if att == 0 else h1
    hd = h1 if att == 0 else h0
    if phase == 1:
        cand = hd & beaters[open_card]
        for i in range(36):
            c = order[i]
            if not (cand >> c) & 1:
                continue
            nhd = hd & ~(1 << c)
            nh0 = ha if att == 0 else nhd
            nh1 = nhd if att == 0 else ha
            ndfn = dfn | (1 << c)
            if ha == 0 or nhd == 0:
                term, v, x0, x1, xa, xc = _end_bout(nh0, nh1, att, True, atk | ndfn)
                if term == 0:
                    v = _value(x0, x1, 0, 0, 0, xa, xc, -1, beaters, rank_mask, order, memo, counter, limit)
            else:
                v = _value(nh0, nh1, atk, ndfn, 0, att, cap, -1, beaters, rank_mask, order, memo, counter, limit)
            if v == -9:
                return -9
            v *= sign
            if v > best:
                best = v
                if best == 1:
                    break
        if best < 1:
            # pick up
            throw = 0
            if _popcount(atk) < cap:
                throw = ha & _rank_cover(atk | dfn, rank_mask)
            if throw:
                v = _value(h0, h1, atk, dfn, 2, att, cap, -1, beaters, rank_mask, order, memo, counter, limit)
            else:
                term, v, x0, x1, xa, xc = _end_bout(h0, h1, att, False, atk | dfn)
                if term == 0:
                    v = _value(x0, x1, 0, 0, 0, xa, xc, -1, beaters, rank_mask, order, memo, counter, limit)
            if v == -9:
                return -9
            v *= sign
            if v > best:
                best = v
    else:
        if phase == 0 and atk == 0:
            cand = ha
        elif _popcount(atk) >= cap:
            cand = 0
        else:
            cand = ha & _rank_cover(atk | dfn, rank_mask)
        for i in range(36):
            c = order[i]
            if not (cand >> c) & 1:
                continue
            nha = ha & ~(1 << c)
            nh0 = nha if att == 0 else hd
            nh1 = hd if att == 0 else nha
            natk = atk | (1 << c)
            if phase == 2:
                if _popcount(natk) >= cap or not (nha & _rank_cover(natk | dfn, rank_mask)):
                    term, v, x0, x1, xa, xc = _end_bout(nh0, nh1, att, False, natk | dfn)
                    if term == 0:
                        v = _value(x0, x1, 0, 0, 0, xa, xc, -1, beaters, rank_mask, order, memo, counter, limit)
                else:
                    v = _value(nh0, nh1, natk, dfn, 2, att, cap, -1, beaters, rank_mask, order, memo, counter, limit)
            else:
                v = _value(nh0, nh1, natk, dfn, 1, att, cap, c, beaters, rank_mask, order, memo, counter, limit)
            if v == -9:
                return -9
            v *= sign
            if v > best:
                best = v
                if best == 1:
                    break
        if best < 1 and atk:
            term, v, x0, x1, xa, xc = _end_bout(h0, h1, att, phase == 0, atk | dfn)
            if term == 0:
                v = _value(x0, x1, 0, 0, 0, xa, xc, -1, beaters, rank_mask, order, memo, counter, limit)
            if v == -9:
                return -9
            v *= sign
            if v > best:
                best = v
    best *= sign
    memo[key] = best
    return best


def new_memo():
    return Dict.empty(key_type=KEY, value_type=types.int64)


class FastSolver:
    """Drop-in replacement for engine.endgame.Solver.value (same state tuples)."""

    def __init__(self, trump: int, node_limit: int = 20_000_000):
        self.trump = trump
        self.node_limit = node_limit
        self.memo = new_memo()
        self.counter = np.zeros(1, dtype=np.int64)
        self.nodes = 0

    def value(self, s) -> int:
        self.counter[0] = 0
        v = _value(*[int(x) for x in s], _BEATERS[self.trump], _RANK_MASK, _ORDER[self.trump],
                   self.memo, self.counter, self.node_limit)
        self.nodes = int(self.counter[0])
        if v == -9:
            self.memo = new_memo()  # partial results are exact, but keep memory bounded
            raise TimeoutError("node limit")
        return int(v)
