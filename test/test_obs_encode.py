import unittest

import numpy as np

from engine.fast_game_state import FastGame
from engine.obs_encode import OBS_DIM, encode_observation


class TestObservation(unittest.TestCase):
    def test_shape_and_hand(self):
        g = FastGame(seed=7)
        s = g.state
        obs = encode_observation(s, 0)
        self.assertEqual(obs.shape, (OBS_DIM,))
        self.assertEqual(obs.dtype, np.float32)
        for c in range(36):
            self.assertEqual(obs[c], float((s.hands[0] >> c) & 1))
        self.assertEqual(obs[180 + s.trump_card], 1.0)
        self.assertEqual(obs[216 + s.trump_suit], 1.0)
        self.assertAlmostEqual(obs[222], 1.0)  # 24 cards left

    def test_known_cards_after_pickup(self):
        g = FastGame(seed=3)
        s = g.state
        a = s.attacker_id
        lead = (s.hands[a] & -s.hands[a]).bit_length() - 1
        g.attack(lead)
        g.pick_up()
        while g.state.phase == 2:
            g.stop()
        obs = encode_observation(g.state, a)
        self.assertEqual(obs[36 + lead], 1.0)  # attacker knows defender holds it
        self.assertEqual(encode_observation(g.state, 1 - a)[36 + lead], 0.0)
