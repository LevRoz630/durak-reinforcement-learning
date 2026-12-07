"""DQN training: the learning agent plays a fixed opponent (random, simple) or a
periodically refreshed frozen copy of itself (self). The agent's seat is random each
episode; transitions are recorded only at the agent's decisions.

Usage: python -m training.train --opponent simple --episodes 20000 --seed 0 --out runs/x
"""

import argparse
import copy
import csv
import json
import os
import time

import numpy as np
import torch

from engine.fast_game_state import DRAW, FastGame
from engine.endgame import state_from_game
from engine.endgame_nb import FastSolver
from evaluation.agents import EndgameSolverAgent, RandomAgent, SimpleAgent
from evaluation.evaluate import evaluate
from training.dqn_agent import DQNAgent, GreedyDQNPolicy
from training.env import apply_action, get_obs
from training.replay_buffer import ReplayBuffer


def _reward(winner: int, me: int) -> float:
    if winner == DRAW:
        return 0.0
    return 1.0 if winner == me else -1.0


def train(
    num_episodes: int = 10_000,
    opponent: str = "random",
    seed: int = 0,
    buffer_capacity: int = 200_000,
    batch_size: int = 64,
    learning_starts: int = 2_000,
    train_freq: int = 2,
    target_update_freq: int = 2_000,
    # Choice (was TODO(human)): linear epsilon decay from 1.0 to 0.05 over the first
    # 40% of episodes, then constant. Reason: a per-episode multiplicative 0.995 decay
    # reaches 0.05 after ~600 episodes, far too early for runs of 10k+ episodes.
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_frac: float = 0.4,
    lr: float = 2.5e-4,
    hidden_dim: int = 256,
    eval_every: int = 0,
    eval_deals: int = 200,
    self_refresh: int = 1_000,
    out: str | None = None,
    # "none": play to the end. "solver": the episode ends when the talon is exhausted and
    # the reward is the exact endgame value (src/engine/endgame.py); if the solver
    # exceeds its node budget the game is played out by SimpleAgent on both sides
    # (counted in eg_timeouts). Uses the numba solver (engine/endgame_nb.py).
    endgame: str = "none",
    eg_node_limit: int = 2_000_000,
    # legacy keyword kept for old callers/tests
    epsilon_decay: float | None = None,
) -> dict:
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    agent = DQNAgent(lr=lr, hidden_dim=hidden_dim, seed=seed)
    buf = ReplayBuffer(capacity=buffer_capacity, seed=seed)

    if opponent == "random":
        opp = RandomAgent(seed + 12345)
    elif opponent == "simple":
        opp = SimpleAgent()
    elif opponent == "simple+eg":
        opp = EndgameSolverAgent(SimpleAgent(), node_limit=2_000_000, fast=True)
    elif opponent == "self":
        opp = GreedyDQNPolicy(copy.deepcopy(agent.q_online))
    else:
        raise ValueError(opponent)

    log_rows = []
    writer = None
    if out:
        os.makedirs(out, exist_ok=True)
        f = open(os.path.join(out, "train_log.csv"), "w", newline="")
        writer = csv.writer(f)
        writer.writerow(["episode", "steps", "epsilon", "score_vs_simple", "ci_lo", "ci_hi",
                         "score_vs_random", "seconds"])
    t0 = time.time()
    step = 0
    stats = {"eg_timeouts": 0}
    eps_episodes = max(1, int(epsilon_frac * num_episodes))
    best = -1.0

    for episode in range(num_episodes):
        epsilon = max(epsilon_end, epsilon_start - (epsilon_start - epsilon_end) * episode / eps_episodes)
        game = FastGame(seed=int(rng.integers(2**31)))
        me = int(rng.integers(2))
        if hasattr(opp, "reset"):
            opp.reset(int(rng.integers(2**31)))

        result = {}

        def finished() -> bool:
            if game.state.done:
                result["r"] = _reward(game.state.winner, me)
                return True
            if endgame == "solver" and not game.state.deck:
                sv = FastSolver(game.state.trump_suit, eg_node_limit)
                try:
                    v = sv.value(state_from_game(game.state))
                    result["r"] = float(v if me == 0 else -v)
                except TimeoutError:
                    simple = SimpleAgent()
                    while not game.state.done:
                        apply_action(game, simple.act(game, game.state.current_player))
                    result["r"] = _reward(game.state.winner, me)
                    stats["eg_timeouts"] += 1
                return True
            return False

        def opp_until_my_turn():
            while not finished() and game.state.current_player != me:
                p = game.state.current_player
                apply_action(game, opp.act(game, p))

        opp_until_my_turn()
        if "r" in result:
            continue
        obs, mask = get_obs(game.state, me), game.legal_mask()
        while True:
            action = agent.select_action(obs, mask, epsilon)
            apply_action(game, action)
            opp_until_my_turn()
            done = "r" in result
            next_obs = get_obs(game.state, me)
            next_mask = game.legal_mask() if not done else np.zeros(38, dtype=bool)
            reward = result["r"] if done else 0.0
            buf.push(obs, action, reward, next_obs, done, next_mask)
            obs, mask = next_obs, next_mask
            step += 1
            # Wait for learning_starts transitions before training: DQN is unstable when
            # the replay buffer is small (correlated samples, poor targets).
            if len(buf) >= learning_starts and step % train_freq == 0:
                agent.update(buf.sample_with_mask(batch_size))
            if step % target_update_freq == 0:
                agent.sync_target()
            if done:
                break

        if opponent == "self" and (episode + 1) % self_refresh == 0:
            opp = GreedyDQNPolicy(copy.deepcopy(agent.q_online))

        if eval_every and ((episode + 1) % eval_every == 0 or episode + 1 == num_episodes):
            pol = GreedyDQNPolicy(agent.q_online)
            # evaluation deals use seeds >= 10^6, disjoint from final-eval seeds (0..)
            if endgame == "solver":
                pol = EndgameSolverAgent(pol, node_limit=2_000_000, fast=True)
                ev_s = evaluate(pol, EndgameSolverAgent(SimpleAgent(), node_limit=2_000_000, fast=True),
                                eval_deals, seed0=10**6)
            else:
                ev_s = evaluate(pol, SimpleAgent(), eval_deals, seed0=10**6)
            ev_r = evaluate(pol, RandomAgent(), eval_deals, seed0=10**6)
            agent.q_online.train()
            row = [episode + 1, step, round(epsilon, 4), ev_s["score"], ev_s["score_ci95"][0],
                   ev_s["score_ci95"][1], ev_r["score"], round(time.time() - t0, 1)]
            log_rows.append(row)
            if writer:
                writer.writerow(row)
                f.flush()
                agent.save(os.path.join(out, "last.pt"))
                if ev_s["score"] > best:
                    best = ev_s["score"]
                    agent.save(os.path.join(out, "best.pt"))

    if out:
        agent.save(os.path.join(out, "last.pt"))
        if writer:
            f.close()
    return {"episodes": num_episodes, "steps": step, "seconds": time.time() - t0, **stats,
            "evals": log_rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponent", default="random")
    ap.add_argument("--episodes", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-deals", type=int, default=200)
    ap.add_argument("--endgame", default="none", choices=["none", "solver"])
    ap.add_argument("--eg-node-limit", type=int, default=2_000_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "config.json"), "w"), indent=1)
    res = train(num_episodes=a.episodes, opponent=a.opponent, seed=a.seed, lr=a.lr,
                hidden_dim=a.hidden, eval_every=a.eval_every, eval_deals=a.eval_deals,
                out=a.out, endgame=a.endgame, eg_node_limit=a.eg_node_limit)
    summary = {k: v for k, v in res.items() if k != "evals"}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary))
