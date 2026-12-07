"""Rule tests for the bitmask engine, plus small fuzz and legacy-comparison runs."""

import unittest

from engine.compare_legacy import run as compare_run
from engine.fast_card import card_id
from engine.fast_game_state import (
    DRAW,
    PHASE_ATTACK,
    PHASE_DEFEND,
    PHASE_PICKUP,
    FastGame,
)
from engine.fuzz import check_accounting, run as fuzz_run

H, D, C, S = 0, 1, 2, 3


def mask(*cards):
    m = 0
    for c in cards:
        m |= 1 << c
    return m


def make_game(hand0, hand1, deck=(), trump=S, attacker=0, first_defense=1):
    """Build a hand-crafted position. Unused cards go to the discard pile."""
    g = FastGame(seed=0)
    s = g.state
    s.hands = [mask(*hand0), mask(*hand1)]
    s.deck = list(deck)
    s.trump_suit = trump
    s.trump_card = deck[0] if deck else card_id(trump, 6)
    s.known = [0, 0]
    s.table_atk = s.table_def = 0
    s.table_def_for = [-1] * 36
    used = s.hands[0] | s.hands[1] | mask(*deck)
    s.discard = ((1 << 36) - 1) & ~used
    s.attacker_id, s.defender_id = attacker, 1 - attacker
    s.phase = PHASE_ATTACK
    s.first_defense_completed = first_defense
    s.bout_cap = min(6, s.hands[s.defender_id].bit_count())
    s.winner = -1
    return g


class TestDeal(unittest.TestCase):
    def test_deal(self):
        g = FastGame(seed=7)
        s = g.state
        self.assertEqual([h.bit_count() for h in s.hands], [6, 6])
        self.assertEqual(len(s.deck), 24)
        self.assertEqual(s.trump_card, s.deck[0])
        check_accounting(s)

    def test_only_two_players(self):
        with self.assertRaises(ValueError):
            FastGame(num_players=3)


class TestBoutCap(unittest.TestCase):
    def test_cap_fixed_at_bout_start(self):
        # Defender starts with 3 cards and covers each attack; the attacker may play
        # 3 cards in total even though the defender's hand shrinks.
        att = [card_id(H, 6), card_id(D, 6), card_id(C, 6), card_id(H, 7)]
        dfn = [card_id(H, 10), card_id(D, 10), card_id(C, 10)]
        g = make_game(att, dfn, deck=[card_id(S, 14)])
        g.attack(card_id(H, 6))
        g.defend(card_id(H, 6), card_id(H, 10))
        self.assertIn(("throw_in", card_id(D, 6)), g.get_legal_actions())
        g.throw_in(card_id(D, 6))
        g.defend(card_id(D, 6), card_id(D, 10))
        # defender now holds 1 card; 2 attacks on table; cap is 3 -> one more allowed
        self.assertIn(("throw_in", card_id(C, 6)), g.get_legal_actions())
        g.throw_in(card_id(C, 6))
        g.defend(card_id(C, 6), card_id(C, 10))
        self.assertEqual(g.get_legal_actions(), [("stop", -1)])

    def test_cap_six(self):
        g = FastGame(seed=1)
        self.assertLessEqual(g.state.bout_cap, 6)


class TestPickUpThrowIn(unittest.TestCase):
    def test_attacker_adds_after_pickup(self):
        att = [card_id(H, 6), card_id(D, 6), card_id(C, 7)]
        dfn = [card_id(H, 7), card_id(D, 7), card_id(C, 8)]
        g = make_game(att, dfn, deck=[card_id(S, 14)])
        g.attack(card_id(H, 6))
        g.pick_up()
        self.assertEqual(g.state.phase, PHASE_PICKUP)
        self.assertEqual(
            set(g.get_legal_actions()), {("throw_in", card_id(D, 6)), ("stop", -1)}
        )
        g.throw_in(card_id(D, 6))
        self.assertEqual(g.get_legal_actions(), [("stop", -1)])
        g.stop()
        s = g.state
        self.assertTrue((s.hands[1] >> card_id(D, 6)) & 1)
        self.assertEqual(s.known[1], mask(card_id(H, 6), card_id(D, 6)))
        self.assertEqual(s.attacker_id, 0)  # attacker keeps attacking after a pick-up
        check_accounting(s)

    def test_pickup_ends_bout_when_nothing_to_add(self):
        att = [card_id(H, 6), card_id(C, 7)]
        dfn = [card_id(H, 7), card_id(D, 8)]
        g = make_game(att, dfn, deck=[card_id(S, 14)])
        g.attack(card_id(H, 6))
        g.pick_up()
        self.assertEqual(g.state.phase, PHASE_ATTACK)
        self.assertEqual(g.state.table_atk, 0)
        self.assertEqual(g.state.hands[1].bit_count(), 3)


class TestGameEnd(unittest.TestCase):
    def test_draw_when_defender_beats_last_card_with_last_card(self):
        g = make_game([card_id(H, 6)], [card_id(H, 7)])
        g.attack(card_id(H, 6))
        self.assertFalse(g.state.done)  # defender still gets to answer
        g.defend(card_id(H, 6), card_id(H, 7))
        self.assertEqual(g.state.winner, DRAW)

    def test_attacker_out_defender_left_with_cards_loses(self):
        g = make_game([card_id(H, 6)], [card_id(H, 7), card_id(D, 9)])
        g.attack(card_id(H, 6))
        g.defend(card_id(H, 6), card_id(H, 7))
        self.assertEqual(g.state.winner, 0)

    def test_attacker_out_defender_picks_up(self):
        g = make_game([card_id(H, 6)], [card_id(H, 7)])
        g.attack(card_id(H, 6))
        g.pick_up()
        self.assertEqual(g.state.winner, 0)

    def test_defender_out_wins(self):
        g = make_game([card_id(H, 6), card_id(D, 9)], [card_id(H, 7)])
        g.attack(card_id(H, 6))
        self.assertEqual(g.state.phase, PHASE_DEFEND)
        g.defend(card_id(H, 6), card_id(H, 7))
        self.assertEqual(g.state.winner, 1)

    def test_trump_card_drawn_last_is_known(self):
        trump = card_id(S, 9)
        g = make_game([card_id(H, 6)], [card_id(H, 7), card_id(H, 8)], deck=[trump])
        g.attack(card_id(H, 6))
        g.defend(card_id(H, 6), card_id(H, 7))
        g.stop()
        s = g.state
        self.assertTrue((s.hands[0] >> trump) & 1)
        self.assertTrue((s.known[0] >> trump) & 1)


class TestFuzzAndLegacy(unittest.TestCase):
    def test_fuzz_small(self):
        r = fuzz_run(500)
        self.assertEqual(r["p0_wins"] + r["p1_wins"] + r["draws"], 500)

    def test_legacy_agrees_or_known_difference(self):
        c = compare_run(300)
        bad = [k for k in c if k.startswith("mismatch")]
        self.assertEqual(bad, [])
        self.assertGreater(c["same_winner"], 0)


if __name__ == "__main__":
    unittest.main()
