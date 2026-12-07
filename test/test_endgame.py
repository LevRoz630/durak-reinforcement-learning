import copy
import random
import unittest

from engine.endgame import Solver, state_from_game
from engine.fast_game_state import PHASE_PICKUP, FastGame
from training.env import apply_action


def random_until_talon_empty(seed):
    rng = random.Random(seed)
    g = FastGame(seed=seed)
    while not g.state.done and g.state.deck:
        legal = [i for i in range(38) if g.legal_mask()[i]]
        apply_action(g, rng.choice(legal))
    return g, rng


def engine_after(g, a):
    g2 = copy.deepcopy(g)
    apply_action(g2, a)
    s = g2.state
    # solver auto-ends a pick-up bout when nothing more can be added
    if not s.done and s.phase == PHASE_PICKUP and not s.throwable():
        g2.stop()
    return g2


class TestEndgameSolver(unittest.TestCase):
    def test_moves_match_engine(self):
        checked = 0
        for seed in range(150):
            g, rng = random_until_talon_empty(seed)
            while not g.state.done:
                sv = Solver(g.state.trump_suit)
                st = state_from_game(g.state)
                moves = dict(sv.moves(st))
                legal = {i for i in range(38) if g.legal_mask()[i]}
                self.assertEqual(set(moves), legal, f"seed {seed}")
                for a, (kind, x) in moves.items():
                    g2 = engine_after(g, a)
                    if kind == "terminal":
                        self.assertTrue(g2.state.done)
                        w = g2.state.winner
                        self.assertEqual(x, 1 if w == 0 else -1 if w == 1 else 0)
                    else:
                        self.assertFalse(g2.state.done)
                        self.assertEqual(state_from_game(g2.state), x)
                    checked += 1
                apply_action(g, rng.choice(sorted(legal)))
        self.assertGreater(checked, 1000)

    def test_optimal_play_realises_value(self):
        solved = 0
        for seed in range(60):
            g, rng = random_until_talon_empty(seed)
            if g.state.done:
                continue
            sv = Solver(g.state.trump_suit, node_limit=300_000)
            try:
                v = sv.value(state_from_game(g.state))
            except TimeoutError:
                continue
            ok = True
            while not g.state.done:
                sv.nodes = 0
                try:
                    _, acts = sv.best_actions(state_from_game(g.state))
                except TimeoutError:
                    ok = False
                    break
                apply_action(g, rng.choice(acts))
                if g.state.phase == PHASE_PICKUP and not g.state.done and not g.state.throwable():
                    g.stop()
            if not ok:
                continue
            w = g.state.winner
            self.assertEqual(v, 1 if w == 0 else -1 if w == 1 else 0)
            solved += 1
        self.assertGreater(solved, 20)


class TestNumbaSolver(unittest.TestCase):
    def test_numba_matches_python(self):
        from engine.endgame_nb import FastSolver

        n = 0
        for seed in range(40):
            g, rng = random_until_talon_empty(seed)
            while not g.state.done:
                st = state_from_game(g.state)
                try:
                    v1 = Solver(g.state.trump_suit, node_limit=100_000).value(st)
                except TimeoutError:
                    v1 = None
                if v1 is not None:
                    self.assertEqual(FastSolver(g.state.trump_suit).value(st), v1)
                    n += 1
                legal = [i for i in range(38) if g.legal_mask()[i]]
                apply_action(g, rng.choice(legal))
        self.assertGreater(n, 100)
