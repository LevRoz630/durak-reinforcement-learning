"""Random-play fuzzer with an independent legality oracle.

At every step it checks:
    - every card is in exactly one place (hands, table, discard, talon);
    - the set of legal actions the engine offers equals the set computed here from
      the rules in docs/rules.md (so nothing illegal is offered, nothing legal missing);
    - known-card tracking is a subset of the owner's hand;
    - bout size never exceeds min(6, defender's hand at bout start);
    - the game ends with a consistent result.

Usage: python -m engine.fuzz N_GAMES [SEED_OFFSET]
"""

import random
import sys
import time

from engine.fast_card import NUM_CARDS, beats, card_rank
from engine.fast_game_state import (
    DRAW,
    PHASE_ATTACK,
    PHASE_DEFEND,
    PHASE_PICKUP,
    FastGame,
    bits,
)

ALL = (1 << NUM_CARDS) - 1


def check_accounting(s) -> None:
    places = [s.hands[0], s.hands[1], s.table_atk, s.table_def, s.discard]
    deck_mask = 0
    for c in s.deck:
        assert not (deck_mask >> c) & 1, "duplicate card in talon"
        deck_mask |= 1 << c
    places.append(deck_mask)
    total = sum(p.bit_count() for p in places)
    union = 0
    for p in places:
        union |= p
    assert union == ALL and total == NUM_CARDS, f"card accounting broken: {total} cards"
    for p in range(2):
        assert s.known[p] & ~s.hands[p] == 0, "known cards not in hand"
    covered = 0
    for a in range(NUM_CARDS):
        d = s.table_def_for[a]
        if d != -1:
            assert (s.table_atk >> a) & 1 and (s.table_def >> d) & 1
            covered |= 1 << d
    assert covered == s.table_def, "defence cards without pairing"


def oracle_actions(s, bout_start_def_size: int) -> set:
    """Legal actions computed directly from the rules."""
    att, dfn = s.attacker_id, s.defender_id
    cap = min(6, bout_start_def_size)
    if s.phase == PHASE_DEFEND:
        acts = {("pick_up", -1)}
        for a in range(NUM_CARDS):
            if (s.table_atk >> a) & 1 and s.table_def_for[a] == -1:
                for d in range(NUM_CARDS):
                    if (s.hands[dfn] >> d) & 1 and beats(d, a, s.trump_suit):
                        acts.add(("defend", a, d))
        return acts
    hand = [c for c in range(NUM_CARDS) if (s.hands[att] >> c) & 1]
    if s.phase == PHASE_ATTACK and s.table_atk == 0:
        return {("attack", c) for c in hand}
    ranks = {card_rank(c) for c in range(NUM_CARDS) if ((s.table_atk | s.table_def) >> c) & 1}
    n_atk = s.table_atk.bit_count()
    acts = {("stop", -1)}
    if n_atk < cap:
        acts |= {("throw_in", c) for c in hand if card_rank(c) in ranks}
    return acts


def apply(game: FastGame, act) -> None:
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


def fuzz_game(seed: int) -> tuple[int, int]:
    """Play one random game with full checks. Returns (winner, steps)."""
    rng = random.Random(seed + 10**9)
    game = FastGame(seed=seed)
    s = game.state
    bout_start = s.hands[s.defender_id].bit_count()
    steps = 0
    while not s.done:
        check_accounting(s)
        if s.table_atk == 0 and s.phase == PHASE_ATTACK:
            bout_start = s.hands[s.defender_id].bit_count()
        offered = game.get_legal_actions()
        assert len(offered) == len(set(offered)), "duplicate legal actions"
        expected = oracle_actions(s, bout_start)
        assert set(offered) == expected, (
            f"seed {seed} step {steps}: offered {sorted(offered)} expected {sorted(expected)}"
        )
        # flat mask agrees with tuple actions
        mask = game.legal_mask()
        flat = set()
        for a in offered:
            flat.add(36 if a[0] == "stop" else 37 if a[0] == "pick_up" else a[-1])
        assert flat == set(int(i) for i in mask.nonzero()[0]), "mask disagrees with actions"
        assert s.table_atk.bit_count() <= min(6, bout_start)
        apply(game, rng.choice(offered))
        steps += 1
        assert steps < 2000, "game did not terminate"
    check_accounting(s)
    assert not s.deck and s.table_atk == 0 and s.table_def == 0
    sizes = [h.bit_count() for h in s.hands]
    if s.winner == DRAW:
        assert sizes == [0, 0]
    else:
        assert sizes[s.winner] == 0 and sizes[1 - s.winner] > 0
    assert s.phase in (PHASE_ATTACK, PHASE_PICKUP, PHASE_DEFEND)
    return s.winner, steps


def run(n_games: int, offset: int = 0) -> dict:
    t0 = time.time()
    outcomes = {0: 0, 1: 0, DRAW: 0}
    total_steps = 0
    for g in range(offset, offset + n_games):
        w, st = fuzz_game(g)
        outcomes[w] += 1
        total_steps += st
    return {
        "games": n_games,
        "seed_offset": offset,
        "p0_wins": outcomes[0],
        "p1_wins": outcomes[1],
        "draws": outcomes[DRAW],
        "mean_steps": total_steps / n_games,
        "seconds": time.time() - t0,
    }


if __name__ == "__main__":
    n = int(sys.argv[1])
    off = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    print(run(n, off), flush=True)
