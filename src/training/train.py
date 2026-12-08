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

from engine.endgame import state_from_game
from engine.endgame_nb import FastSolver
from engine.fast_game_state import ACTION_DIM, DRAW, FastGame
from engine.obs_encode import encode_observation
from evaluation.agents import EndgameSolverAgent, RandomAgent, SimpleAgent
from evaluation.evaluate import evaluate, make_agent
from training.dqn_agent import DQNAgent, GreedyDQNPolicy
from training.replay_buffer import ReplayBuffer

# --opponent name -> evaluation.evaluate.make_agent spec. Note that the training
# opponent "simple+eg" uses the numba solver with a 2M-node budget ("simple+egfast").
OPPONENTS = {"random": "random", "simple": "simple", "simple+eg": "simple+egfast"}


def episode_reward(game: FastGame, me: int, endgame: str, eg_node_limit: int, stats: dict) -> float | None:
    """Reward for player `me` if the episode is over, else None.

    endgame == "none": the episode ends with the game (win +1, draw 0, loss -1).
    endgame == "solver": the episode ends when the talon is exhausted and the reward is
    the exact endgame value from the numba solver (engine/endgame_nb.py); if the solver
    exceeds its node budget the game is played out by SimpleAgent on both sides
    (counted in stats["eg_timeouts"])."""
    s = game.state
    if not s.done:
        if endgame != "solver" or s.deck:
            return None
        try:
            v = FastSolver(s.trump_suit, eg_node_limit).value(state_from_game(s))
            return float(v if me == 0 else -v)
        except TimeoutError:
            stats["eg_timeouts"] += 1
            simple = SimpleAgent()
            while not s.done:
                game.step(simple.act(game, s.current_player))
    if s.winner == DRAW:
        return 0.0
    return 1.0 if s.winner == me else -1.0


def in_training_eval(agent: DQNAgent, endgame: str, eval_deals: int) -> tuple[dict, dict]:
    """Greedy policy against simple (both with the numba solver if endgame == "solver")
    and against random. Deals use seeds >= 10^6, disjoint from final-eval seeds (0..)."""
    pol, reference = GreedyDQNPolicy(agent.q_online), "simple"
    if endgame == "solver":
        pol, reference = EndgameSolverAgent(pol, node_limit=2_000_000, fast=True), "simple+egfast"
    ev_simple = evaluate(pol, make_agent(reference), eval_deals, seed0=10**6)
    ev_random = evaluate(pol, RandomAgent(), eval_deals, seed0=10**6)
    agent.q_online.train()
    return ev_simple, ev_random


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
    endgame: str = "none",  # "none" or "solver", see episode_reward
    eg_node_limit: int = 2_000_000,
) -> dict:
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    agent = DQNAgent(lr=lr, hidden_dim=hidden_dim, seed=seed)
    buf = ReplayBuffer(capacity=buffer_capacity, seed=seed)

    def frozen_self():
        return GreedyDQNPolicy(copy.deepcopy(agent.q_online))

    if opponent == "self":
        opp = frozen_self()
    elif opponent in OPPONENTS:
        opp = make_agent(OPPONENTS[opponent])
    else:
        raise ValueError(opponent)

    log_rows = []
    log_file = writer = None
    if out:
        os.makedirs(out, exist_ok=True)
        log_file = open(os.path.join(out, "train_log.csv"), "w", newline="")
        writer = csv.writer(log_file)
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
        opp.reset(int(rng.integers(2**31)))

        def opponent_moves() -> float | None:
            """Let the opponent play until it is the agent's turn or the episode ends.
            Returns the episode reward if it ended, else None."""
            while True:
                reward = episode_reward(game, me, endgame, eg_node_limit, stats)
                if reward is not None or game.state.current_player == me:
                    return reward
                game.step(opp.act(game, game.state.current_player))

        # The agent always gets to move before the talon can run out, so the episode
        # cannot end here.
        opponent_moves()
        obs, mask = encode_observation(game.state, me), game.legal_mask()
        done = False
        while not done:
            action = agent.select_action(obs, mask, epsilon)
            game.step(action)
            reward = opponent_moves()
            done = reward is not None
            next_obs = encode_observation(game.state, me)
            next_mask = np.zeros(ACTION_DIM, dtype=bool) if done else game.legal_mask()
            buf.push(obs, action, reward if done else 0.0, next_obs, done, next_mask)
            obs, mask = next_obs, next_mask
            step += 1
            # Wait for learning_starts transitions before training: DQN is unstable when
            # the replay buffer is small (correlated samples, poor targets).
            if len(buf) >= learning_starts and step % train_freq == 0:
                agent.update(buf.sample(batch_size))
            if step % target_update_freq == 0:
                agent.sync_target()

        if opponent == "self" and (episode + 1) % self_refresh == 0:
            opp = frozen_self()

        if eval_every and ((episode + 1) % eval_every == 0 or episode + 1 == num_episodes):
            ev_s, ev_r = in_training_eval(agent, endgame, eval_deals)
            row = [episode + 1, step, round(epsilon, 4), ev_s["score"], ev_s["score_ci95"][0],
                   ev_s["score_ci95"][1], ev_r["score"], round(time.time() - t0, 1)]
            log_rows.append(row)
            if out:
                writer.writerow(row)
                log_file.flush()
                agent.save(os.path.join(out, "last.pt"))
                if ev_s["score"] > best:
                    best = ev_s["score"]
                    agent.save(os.path.join(out, "best.pt"))

    if out:
        agent.save(os.path.join(out, "last.pt"))
        log_file.close()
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
