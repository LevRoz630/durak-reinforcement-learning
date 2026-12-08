"""The batched runner must reproduce the unbatched code game by game."""

import random

import numpy as np
import torch

from engine.fast_game_state import FastGame
from engine.obs_encode import encode_observation
from evaluation.agents import SimpleAgent
from evaluation.evaluate import evaluate, play
from training.common import GreedyNet, pack_obs, unpack_obs
from training.dqn_agent import GreedyDQNPolicy, QNetwork
from training.runner import (BatchSimple, encode_batch, evaluate_batch, legal_bits,
                             masks_from_bits, play_games)


def test_obs_and_masks_match_engine():
    for seed in range(60):
        rng = random.Random(seed)
        g = FastGame(seed=seed)
        while not g.state.done:
            s = g.state
            p = s.current_player
            lb = legal_bits(s)
            mask = g.legal_mask()
            assert np.array_equal(masks_from_bits([lb])[0], mask)
            for who in (p, 1 - p):
                ref = encode_observation(s, who)
                got = encode_batch([s], [who])[0]
                assert np.array_equal(ref, got)
                assert np.array_equal(unpack_obs(pack_obs(ref)), ref)
            g.step(int(rng.choice(list(np.flatnonzero(mask)))))


def _unbatched_winners(a, b, n_deals, seed0):
    out = []
    for k in range(n_deals):
        for a_seat in (0, 1):
            agents = [a, b] if a_seat == 0 else [b, a]
            out.append(play(seed0 + k, agents, 0)[0])
    return out


def test_simple_vs_simple_matches():
    winners, _ = play_games(list(range(300)), [(BatchSimple(), BatchSimple())] * 300, width=64)
    ref = [play(s, [SimpleAgent(), SimpleAgent()], 0)[0] for s in range(300)]
    assert winners == ref


def test_fixed_network_vs_simple_matches():
    torch.manual_seed(3)
    net = QNetwork().eval()
    ev = evaluate_batch(GreedyNet(net), BatchSimple(), 150, seed0=500, width=37)
    ref = _unbatched_winners(GreedyDQNPolicy(net), SimpleAgent(), 150, 500)
    assert ev["winners"] == ref
    ev_ref = evaluate(GreedyDQNPolicy(net), SimpleAgent(), 150, seed0=500)
    assert abs(ev["score"] - ev_ref["score"]) < 1e-12


def test_recorded_trajectories_cover_every_decision():
    torch.manual_seed(0)
    pol = GreedyNet(QNetwork().eval())
    winners, trajs = play_games(list(range(20)), [(pol, pol)] * 20, width=8, record=[pol])
    assert len(trajs) == 40
    for t in trajs:
        g = FastGame(seed=t.seed)
        i = 0
        while not g.state.done:
            if g.state.current_player == t.seat:
                assert np.array_equal(t.obs[i], encode_observation(g.state, t.seat))
                assert t.masks[i][t.actions[i]]
                g.step(int(t.actions[i]))
                i += 1
            else:
                g.step(int(GreedyDQNPolicy(pol.net).act(g, g.state.current_player)))
        assert i == len(t.actions)
        assert winners[t.seed] == g.state.winner
