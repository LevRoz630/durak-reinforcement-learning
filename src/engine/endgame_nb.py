"""Numba version of the exact endgame solver (same algorithm as engine/endgame.py:
memoised minimax over {-1, 0, +1} for player 0, cut-off when the mover finds a win,
same move ordering). Checked against the Python solver in test/test_endgame.py.

Both solvers are kept on purpose. The Python one is the readable reference, provides
the move generator, and produced the committed A1/A2 results; this one produced Part B.
Their node counts differ (different memo), so swapping one for the other changes which
positions run over budget.

Memo: a fixed-size replacement hash table in a numpy array, one per trump suit, shared
across positions (keys do not include the trump). ~13x faster than the Python solver
after a one-time JIT compile of ~30 s per process. `cache=True` is not used: it
segfaulted with this recursive function.
"""

import numpy as np
from numba import njit

from engine.endgame import ORDER
from engine.fast_game_state import BEATERS, RANK_MASK

_BEATERS = np.array(BEATERS, dtype=np.int64)  # [trump][atk]
_RANK_MASK = np.array(RANK_MASK, dtype=np.int64)
_ORDER = np.array(ORDER, dtype=np.int64)  # [trump][i]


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


_EMPTY = 99
TABLE_BITS = 20
_TABLES: dict = {}  # one shared table per trump suit (entries stay valid across positions)


@njit
def _lookup(memo, k0, k1, k2, k3):
    """Slot holding this key, or the slot to write it to (linear probing over 8 slots,
    then replace the first slot of the run: a replacement table, results stay exact)."""
    mask = memo.shape[1] - 1
    h = (k0 * 0x9E3779B97F4A7C15) ^ (k1 * 0xC2B2AE3D27D4EB4F) ^ (k2 * 0x165667B19E3779F9) ^ (k3 * 0x27D4EB2F165667C5)
    h ^= h >> 29
    start = h & mask
    for i in range(8):
        s = (start + i) & mask
        if memo[4, s] == _EMPTY:
            return s
        if memo[0, s] == k0 and memo[1, s] == k1 and memo[2, s] == k2 and memo[3, s] == k3:
            return s
    return start


@njit
def _value(h0, h1, atk, dfn, phase, att, cap, open_card, beaters, rank_mask, order, memo, counter, limit):
    k0 = h0 | (phase << 36) | (att << 38) | (cap << 39) | ((open_card + 1) << 43)
    slot = _lookup(memo, k0, h1, atk, dfn)
    if memo[4, slot] != _EMPTY and memo[0, slot] == k0 and memo[1, slot] == h1 and memo[2, slot] == atk and memo[3, slot] == dfn:
        return memo[4, slot]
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
    slot = _lookup(memo, k0, h1, atk, dfn)
    memo[0, slot] = k0
    memo[1, slot] = h1
    memo[2, slot] = atk
    memo[3, slot] = dfn
    memo[4, slot] = best
    return best


class FastSolver:
    """Drop-in replacement for engine.endgame.Solver.value (same state tuples), except
    that the node budget applies to each value() call separately."""

    def __init__(self, trump: int, node_limit: int = 20_000_000):
        self.trump = trump
        self.node_limit = node_limit
        if trump not in _TABLES:
            _TABLES[trump] = np.zeros((5, 1 << TABLE_BITS), dtype=np.int64)
            _TABLES[trump][4, :] = _EMPTY
        self.memo = _TABLES[trump]
        self.nodes = 0

    def value(self, s) -> int:
        counter = np.zeros(1, dtype=np.int64)
        v = _value(*[int(x) for x in s], _BEATERS[self.trump], _RANK_MASK, _ORDER[self.trump],
                   self.memo, counter, self.node_limit)
        self.nodes = int(counter[0])
        if v == -9:
            raise TimeoutError("node limit")
        return int(v)
