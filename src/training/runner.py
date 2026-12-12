"""Batched game runner shared by every learner and by the batched evaluation harness.

The engine is pure Python, so per-game work (stepping, legal moves) stays a Python loop,
but everything that touches a network is batched: at every step the runner groups the
live games by the policy whose turn it is and makes one call per policy. Observations
and legal masks are built for the whole group at once from the engine's bitmasks.

Batched policy interface:
    policy.needs_obs                      bool, False for rule-based policies
    policy.act(states, players, obs, masks, legal) -> (actions, extras)
        states   list of FastGameState (one per game in the group)
        players  int array, the seat to move in each game
        obs      float32 (n, OBS_DIM) or None if not needs_obs
        masks    bool (n, ACTION_DIM)
        legal    list of int legal-action bitmasks (bit 36 stop, bit 37 pick up)
        actions  int array (n,)
        extras   dict of arrays (n, ...) to store with recorded steps, or None
"""

from dataclasses import dataclass, field

import numpy as np

from engine.fast_card import NUM_CARDS
from engine.fast_game_state import (
    ACTION_DIM, BEATERS, DRAW, PHASE_DEFEND, PICK_UP, RANK, STOP, SUIT, FastGame, bits,
)
from engine.obs_encode import OBS_DIM

_SHIFTS36 = np.arange(36, dtype=np.int64)
_SHIFTS38 = np.arange(38, dtype=np.int64)


def legal_bits(s) -> int:
    """Legal flat actions of state s as an int bitmask (same set as FastGame.legal_mask)."""
    if s.done:
        return 0
    if s.phase == PHASE_DEFEND:
        beat = 0
        for atk in bits(s.uncovered_atk):
            beat |= BEATERS[s.trump_suit][atk]
        return (s.hands[s.defender_id] & beat) | (1 << PICK_UP)
    if not s.table_atk:
        return s.hands[s.attacker_id]
    return s.throwable() | (1 << STOP)


def masks_from_bits(legal: list[int]) -> np.ndarray:
    """bool (n, ACTION_DIM) from legal-action bitmasks."""
    arr = np.array(legal, dtype=np.int64)
    return ((arr[:, None] >> _SHIFTS38) & 1).astype(np.bool_)


def encode_batch(states: list, players) -> np.ndarray:
    """Vectorised engine.obs_encode.encode_observation for many states (identical values)."""
    n = len(states)
    m = np.empty((n, 5), dtype=np.int64)
    sc = np.empty((n, 9), dtype=np.float32)
    idx = np.empty((n, 3), dtype=np.int64)
    for i, (s, p) in enumerate(zip(states, players)):
        o = 1 - p
        m[i, 0] = s.hands[p]
        m[i, 1] = s.known[o]
        m[i, 2] = s.table_atk
        m[i, 3] = s.table_def
        m[i, 4] = s.discard
        idx[i, 0] = 180 + s.trump_card
        idx[i, 1] = 216 + s.trump_suit
        idx[i, 2] = 223 + s.phase
        sc[i, 0] = s.hands[o].bit_count()
        sc[i, 1] = s.hands[p].bit_count()
        sc[i, 2] = len(s.deck)
        sc[i, 3] = 1.0 if s.attacker_id == p else 0.0
        sc[i, 4] = s.bout_cap - s.table_atk.bit_count()
        sc[i, 5] = s.first_defense_completed
    obs = np.zeros((n, OBS_DIM), dtype=np.float32)
    obs[:, :180] = ((m[:, :, None] >> _SHIFTS36) & 1).reshape(n, 180)
    rows = np.arange(n)
    for j in range(3):
        obs[rows, idx[:, j]] = 1.0
    # Same float32 arithmetic as encode_observation (value / constant in float64, then cast).
    obs[:, 220] = (sc[:, 0].astype(np.float64) / 6.0).astype(np.float32)
    obs[:, 221] = (sc[:, 1].astype(np.float64) / 6.0).astype(np.float32)
    obs[:, 222] = (sc[:, 2].astype(np.float64) / 24.0).astype(np.float32)
    obs[:, 226] = sc[:, 3]
    obs[:, 227] = (sc[:, 4].astype(np.float64) / 6.0).astype(np.float32)
    obs[:, 228] = sc[:, 5]
    return obs


# ---------------------------------------------------------------- move history
# Night 2 (move history, as DouZero): the last `hist_len` moves of the game, most recent
# first, each as a one-hot over the 38 flat actions plus one value that is 1 if the move
# was made by the observing player. Empty slots (start of the game) are all zero. The
# runner appends (player, action) to state._hist after every step.
HIST_SLOT = ACTION_DIM + 1


def history_dim(hist_len: int) -> int:
    return hist_len * HIST_SLOT


def encode_history(states: list, players, hist_len: int) -> np.ndarray:
    n = len(states)
    out = np.zeros((n, hist_len, HIST_SLOT), dtype=np.float32)
    for i, (s, p) in enumerate(zip(states, players)):
        h = getattr(s, "_hist", None)
        if not h:
            continue
        for j, (who, a) in enumerate(reversed(h[-hist_len:])):
            out[i, j, a] = 1.0
            if who == p:
                out[i, j, ACTION_DIM] = 1.0
    return out.reshape(n, hist_len * HIST_SLOT)


def encode_for(pol, states: list, players) -> np.ndarray:
    """The observation a policy expects: the shared 229 values, plus the move history if
    the policy has hist_len > 0."""
    obs = encode_batch(states, players)
    k = getattr(pol, "hist_len", 0)
    if k:
        obs = np.concatenate([obs, encode_history(states, players, k)], 1)
    return obs


# ---------------------------------------------------------------- rule-based policies
# SimpleAgent's key (is_trump, rank, suit) as a card order, one per trump suit.
SIMPLE_ORDER = [sorted(range(NUM_CARDS), key=lambda c, t=t: (SUIT[c] == t, RANK[c], SUIT[c]))
                for t in range(4)]


def simple_action(s, legal: int) -> int:
    """SimpleAgent's move (evaluation.agents.SimpleAgent.act) from a legal bitmask."""
    if legal & ((1 << NUM_CARDS) - 1):
        for c in SIMPLE_ORDER[s.trump_suit]:
            if (legal >> c) & 1:
                return c
    return STOP if (legal >> STOP) & 1 else PICK_UP


class BatchSimple:
    """Batched SimpleAgent (lowest non-trump first, stop or pick up only when no card)."""

    name = "simple"
    needs_obs = False

    def act(self, states, players, obs, masks, legal):
        return np.array([simple_action(s, lb) for s, lb in zip(states, legal)]), None


class BatchRandom:
    name = "random"
    needs_obs = False

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, states, players, obs, masks, legal):
        out = np.empty(len(legal), dtype=np.int64)
        for i in range(len(legal)):
            choices = np.flatnonzero(masks[i])
            out[i] = choices[self.rng.integers(len(choices))]
        return out, None


# ---------------------------------------------------------------- the runner
@dataclass
class Trajectory:
    """The recorded decisions of one seat in one finished game."""
    obs: np.ndarray          # float32 (T, OBS_DIM)
    masks: np.ndarray        # bool (T, ACTION_DIM)
    actions: np.ndarray      # int64 (T,)
    reward: float            # +1 win, 0 draw, -1 loss for this seat
    extras: dict = field(default_factory=dict)
    final_obs: np.ndarray | None = None  # observation at the end of the game
    seed: int = 0
    seat: int = 0


def outcome(winner: int, seat: int) -> float:
    if winner == DRAW:
        return 0.0
    return 1.0 if winner == seat else -1.0


def play_games(seeds, seat_policies, width: int = 256, record=None, final_obs: bool = False):
    """Play the games FastGame(seed=seeds[k]) with seat_policies[k] = (policy seat 0,
    policy seat 1), at most `width` at once. Returns (winners, trajectories): winners[k]
    is 0, 1 or DRAW; trajectories lists a Trajectory for every (game, seat) whose policy
    is in `record` (a collection of policy objects), in order of game completion.

    Each policy is called once per step for all live games where it is to move."""
    record_ids = {id(p) for p in (record or [])}
    n = len(seeds)
    winners = [None] * n
    trajs = []
    live = []  # [k, game, buffers per seat or None]
    nxt = 0

    def refill():
        nonlocal nxt
        while len(live) < width and nxt < n:
            k = nxt
            nxt += 1
            bufs = [([], [], [], []) if id(seat_policies[k][p]) in record_ids else None
                    for p in (0, 1)]
            live.append([k, FastGame(seed=seeds[k]), bufs])

    refill()
    while live:
        groups = {}
        for slot in live:
            s = slot[1].state
            pol = seat_policies[slot[0]][s.current_player]
            groups.setdefault(id(pol), (pol, []))[1].append(slot)
        for pol, slots in groups.values():
            states = [sl[1].state for sl in slots]
            players = np.array([s.current_player for s in states])
            legal = [legal_bits(s) for s in states]
            masks = masks_from_bits(legal)
            obs = encode_for(pol, states, players) if pol.needs_obs else None
            actions, extras = pol.act(states, players, obs, masks, legal)
            rec = id(pol) in record_ids
            for i, sl in enumerate(slots):
                if rec:
                    if obs is None:
                        raise ValueError("recorded policies must set needs_obs")
                    b = sl[2][players[i]]
                    b[0].append(obs[i])
                    b[1].append(masks[i])
                    b[2].append(int(actions[i]))
                    b[3].append({k: v[i] for k, v in extras.items()} if extras else None)
                st = sl[1].state
                if not hasattr(st, "_hist"):
                    st._hist = []
                st._hist.append((int(players[i]), int(actions[i])))
                sl[1].step(int(actions[i]))
        still = []
        for sl in live:
            g = sl[1]
            if not g.state.done:
                still.append(sl)
                continue
            k = sl[0]
            winners[k] = g.state.winner
            for p in (0, 1):
                b = sl[2][p]
                if b is None or not b[0]:
                    continue
                ex = {}
                if b[3][0] is not None:
                    ex = {key: np.array([e[key] for e in b[3]]) for key in b[3][0]}
                fo = encode_for(seat_policies[k][p], [g.state], [p])[0] if final_obs else None
                trajs.append(Trajectory(np.array(b[0]), np.array(b[1]), np.array(b[2], dtype=np.int64),
                                        outcome(g.state.winner, p), ex, fo, seeds[k], p))
        live[:] = still
        refill()
    return winners, trajs


def evaluate_batch(a, b, n_deals: int, seed0: int = 0, width: int = 256) -> dict:
    """Seat-swapped evaluation (same deals, seats and statistics as
    evaluation.evaluate.evaluate) with batched policies a and b."""
    import math

    seeds, seats = [], []
    for k in range(n_deals):
        for a_seat in (0, 1):
            seeds.append(seed0 + k)
            seats.append((a, b) if a_seat == 0 else (b, a))
    winners, _ = play_games(seeds, seats, width=width)
    pair = np.empty(n_deals)
    wins = draws = losses = 0
    for k in range(n_deals):
        s = 0.0
        for a_seat in (0, 1):
            w = winners[2 * k + a_seat]
            if w == DRAW:
                draws += 1
                s += 0.5
            elif w == a_seat:
                wins += 1
                s += 1.0
            else:
                losses += 1
        pair[k] = s / 2
    mean = float(pair.mean())
    half = 1.96 * float(pair.std(ddof=1)) / math.sqrt(n_deals) if n_deals > 1 else 0.0
    n_games = 2 * n_deals
    return {"n_deals": n_deals, "n_games": n_games, "seed0": seed0, "score": mean,
            "score_ci95": [mean - half, mean + half], "win_rate": wins / n_games,
            "draw_rate": draws / n_games, "loss_rate": losses / n_games,
            "winners": winners}
