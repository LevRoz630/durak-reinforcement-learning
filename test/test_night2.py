"""Night 2 additions: move history in the observation, policy loading, best response."""
import os
import tempfile
import unittest

import numpy as np

from engine.fast_game_state import ACTION_DIM, FastGame
from engine.obs_encode import OBS_DIM
from training.runner import (HIST_SLOT, BatchSimple, encode_batch, encode_for, encode_history,
                             evaluate_batch, legal_bits, play_games, simple_action)


class Hist:
    """SimpleAgent's moves, with a history observation that is checked at every call."""
    needs_obs = True

    def __init__(self, k):
        self.hist_len = k
        self.calls = 0

    def act(self, states, players, obs, masks, legal):
        assert obs.shape[1] == OBS_DIM + self.hist_len * HIST_SLOT
        for i, (s, p) in enumerate(zip(states, players)):
            h = obs[i, OBS_DIM:].reshape(self.hist_len, HIST_SLOT)
            n = len(getattr(s, "_hist", []))
            assert h[:, :ACTION_DIM].sum() == min(n, self.hist_len)
            if n:
                who, a = s._hist[-1]
                assert h[0, a] == 1.0 and h[0, ACTION_DIM] == float(who == p)
        self.calls += len(states)
        return BatchSimple().act(states, players, obs, masks, legal)


class TestHistory(unittest.TestCase):
    def test_encoding_matches_moves(self):
        g = FastGame(seed=7)
        s = g.state
        s._hist = []
        moves = []
        for _ in range(5):
            p = s.current_player
            a = simple_action(s, legal_bits(s))
            s._hist.append((p, a))
            moves.append((p, a))
            g.step(a)
        k = 8
        h = encode_history([s], [0], k).reshape(k, HIST_SLOT)
        for j, (who, a) in enumerate(reversed(moves)):
            self.assertEqual(h[j, a], 1.0)
            self.assertEqual(h[j].sum(), 1.0 + (who == 0))
            self.assertEqual(h[j, ACTION_DIM], float(who == 0))
        self.assertEqual(h[len(moves):].sum(), 0.0)
        full = encode_for(Hist(k), [s], [0])
        self.assertEqual(full.shape, (1, OBS_DIM + k * HIST_SLOT))
        np.testing.assert_array_equal(full[0, :OBS_DIM], encode_batch([s], [0])[0])

    def test_window_keeps_most_recent(self):
        g = FastGame(seed=3)
        s = g.state
        s._hist = [(i % 2, i % ACTION_DIM) for i in range(20)]
        h = encode_history([s], [1], 4).reshape(4, HIST_SLOT)
        self.assertEqual(int(h[0, :ACTION_DIM].argmax()), 19)
        self.assertEqual(int(h[3, :ACTION_DIM].argmax()), 16)

    def test_runner_records_history(self):
        h = Hist(4)
        _, trajs = play_games([1, 2], [(BatchSimple(), h), (h, BatchSimple())], record=[h])
        self.assertGreater(h.calls, 10)
        self.assertEqual(trajs[0].obs.shape[1], OBS_DIM + 4 * HIST_SLOT)


class TestLearnersWithHistory(unittest.TestCase):
    def test_ppo_dmc_hist_and_load(self):
        from training.dmc import DMC
        from training.policies import load_policy
        from training.ppo import PPO
        with tempfile.TemporaryDirectory() as d:
            for name, cls in (("ppo", PPO), ("dmc", DMC)):
                lr = cls(1, 64, games_per_iter=16, hist_len=8)
                lr.train_chunk()
                lr.save(os.path.join(d, "last.pt"))
                pol = load_policy(d, learner=name)
                self.assertEqual(pol.hist_len, 8)
                ev = evaluate_batch(pol, BatchSimple(), 5)
                self.assertEqual(ev["n_games"], 10)


class TestBestResponse(unittest.TestCase):
    def test_br_chunk_against_simple(self):
        from training.best_response import PPOBestResponse
        br = PPOBestResponse(1, 32, BatchSimple(), games_per_iter=16)
        d = br.train_chunk()
        self.assertEqual(br.games, 16)
        self.assertGreater(d["samples"], 0)
        seats = br.seat_policies(4)
        self.assertIs(seats[0][0], br.pol)
        self.assertIs(seats[1][1], br.pol)


if __name__ == "__main__":
    unittest.main()
