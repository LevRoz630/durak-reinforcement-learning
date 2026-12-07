"""Random-play throughput. Usage: python -m engine.bench N_GAMES OUT_JSON"""

import json
import sys
import time

import numpy as np

from engine.fast_game_state import FastGame
from engine.obs_encode import encode_observation
from training.env import apply_action


def bench(n: int, with_obs: bool) -> float:
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    for seed in range(n):
        g = FastGame(seed=seed)
        while not g.state.done:
            if with_obs:
                encode_observation(g.state, g.state.current_player)
            legal = np.flatnonzero(g.legal_mask())
            apply_action(g, int(legal[rng.integers(len(legal))]))
    return n / (time.perf_counter() - t0)


if __name__ == "__main__":
    n = int(sys.argv[1])
    res = {
        "games": n,
        "games_per_sec_engine_only": round(bench(n, False), 1),
        "games_per_sec_with_obs": round(bench(n, True), 1),
        "note": "single process, random legal actions via flat mask, Python 3.12",
    }
    print(res)
    json.dump(res, open(sys.argv[2], "w"), indent=1)
