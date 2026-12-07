"""Lock-step comparison of the new engine with the legacy pure-Python engine.

Both engines use the same seed (identical deal) and the same random policy. At each
step the legal action sets are compared. Known rule differences (see docs/rules.md,
"Differences from the legacy engine") are classified; anything else is a bug.

    cap        throw-in options differ because of the bout cap rule
               (legacy: 5 before the first successful defence, then the defender's
               *current* hand size; new: min(6, defender's hand at bout start)).
    pickup     after a pick-up the new engine lets the attacker add cards; we bridge
               this by having the attacker add nothing ("stop"), which is the legacy rule.
    game_end   the legacy engine ends the game the moment a hand empties with the talon
               empty; the new engine finishes the bout (and allows draws).

Usage: python -m engine.compare_legacy N_GAMES
"""

import random
import sys
from collections import Counter

from engine.fast_game_state import PHASE_PICKUP, FastGame
from engine.legacy.game import Game


def cid(card) -> int:
    return int(card.suit) * 9 + int(card.rank) - 6


def legacy_actions(game: Game) -> set:
    out = set()
    for a in game.get_legal_actions():
        if a[0] == "defend":
            out.add(("defend", cid(a[1]), cid(a[2])))
        elif a[0] in ("attack", "throw_in"):
            out.add((a[0], cid(a[1])))
        else:
            out.add((a[0], -1))
    return out


def apply_legacy(game: Game, act) -> None:
    from engine.legacy.card import Card, Rank, Suit

    def card(c):
        return Card(Suit(c // 9), Rank(c % 9 + 6))

    kind = act[0]
    if kind == "attack":
        game.attack(card(act[1]))
    elif kind == "throw_in":
        game.throw_in(card(act[1]))
    elif kind == "defend":
        game.defend(card(act[1]), card(act[2]))
    elif kind == "stop":
        game.stop()
    else:
        game.pick_up()


def apply_new(game: FastGame, act) -> None:
    kind = act[0]
    if kind == "attack":
        game.attack(act[1])
    elif kind == "throw_in":
        game.throw_in(act[1])
    elif kind == "defend":
        game.defend(act[1], act[2])
    elif kind == "stop":
        game.stop()
    else:
        game.pick_up()


def same_state(old: Game, new: FastGame) -> bool:
    o, n = old.state, new.state
    for p in range(2):
        if {cid(c) for c in o.hands[p]} != {i for i in range(36) if (n.hands[p] >> i) & 1}:
            return False
    return (
        [cid(c) for c in o.deck.cards] == n.deck
        and o.attacker_id == n.attacker_id
        and int(o.phase) == n.phase
    )


def compare_game(seed: int) -> tuple[str, int]:
    """Returns (outcome, steps_in_agreement). outcome in
    {'same_winner', 'cap', 'game_end', 'mismatch:<detail>'}."""
    rng = random.Random(seed)
    old, new = Game(seed=seed), FastGame(seed=seed)
    if not same_state(old, new):
        return "mismatch:deal", 0
    steps = 0
    while True:
        if old.state.winner is not None or new.state.done:
            if old.state.winner is not None and new.state.done and old.state.winner == new.state.winner:
                return "same_winner", steps
            if new.state.done and old.state.winner is None:
                return "mismatch:new_ended_first", steps
            if not new.state.done:
                # legacy ended instantly; the empty hand must belong to its winner,
                # with the talon empty, and the new engine must still be mid-bout
                w = old.state.winner
                ok = not old.state.hands[w] and not new.state.deck and new.state.table_atk
                return ("game_end_legacy_instant" if ok else "mismatch:end"), steps
            return "game_end_winner_differs", steps
        lo = legacy_actions(old)
        nw = set(new.get_legal_actions())
        if lo != nw:
            only_throw = all(a[0] == "throw_in" for a in lo ^ nw)
            if only_throw:
                return "cap", steps
            return f"mismatch:actions {sorted(lo ^ nw)}", steps
        act = rng.choice(sorted(lo))
        apply_legacy(old, act)
        apply_new(new, act)
        if new.state.phase == PHASE_PICKUP and not new.state.done:
            new.stop()  # bridge: attacker adds nothing, as in the legacy rules
        steps += 1
        if old.state.winner is None and not new.state.done and not same_state(old, new):
            return "mismatch:state", steps


def run(n_games: int) -> Counter:
    c: Counter = Counter()
    steps = 0
    for seed in range(n_games):
        outcome, st = compare_game(seed)
        c[outcome] += 1
        steps += st
    c["total_steps_in_agreement"] = steps
    return c


if __name__ == "__main__":
    print(dict(run(int(sys.argv[1]))))
