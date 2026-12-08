"""Fixed-seed behaviour snapshot of the engine, endgame solvers, evaluation and training.

Usage (from the repo root):
    python scripts/check_behaviour.py --write   # record runs/simplify-ref/snapshot.json
    python scripts/check_behaviour.py           # recompute and compare with the reference

Each section is a dict of hashes and numbers; a refactor that changes nothing computed
must reproduce every one of them exactly. Sections:
    engine    2,000 random games: every action, full state, legal actions, observations
    solvers   500 talon-exhaustion positions: value and node count, Python and numba
    eval_eg   simple+eg against simple, 200 seat-swapped deals (every action hashed)
    eval_B    Part B evaluation of runs/h2_s1/best.pt over 50 deals (if it exists)
    train_*   300-episode DQN runs: loss sequence, final weights, evaluation rows
The numba solver shares its memo tables within a process, so its node counts depend
on the order of the sections. The order is fixed; do not reorder.
"""

import csv
import hashlib
import json
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from engine.endgame import Solver, state_from_game  # noqa: E402
from engine.endgame_nb import FastSolver  # noqa: E402
from engine.fast_game_state import FastGame  # noqa: E402
from engine.obs_encode import encode_observation  # noqa: E402
from evaluation.agents import SimpleAgent  # noqa: E402
from evaluation.evaluate import evaluate, make_agent  # noqa: E402
from training.dqn_agent import DQNAgent  # noqa: E402
from training.train import train  # noqa: E402

REF = "runs/simplify-ref/snapshot.json"
CHECKPOINT = "runs/h2_s1/best.pt"


def state_repr(s) -> str:
    return repr((s.hands, s.known, s.table_atk, s.table_def, s.table_def_for, s.discard, s.deck,
                 s.trump_card, s.trump_suit, s.attacker_id, s.defender_id, s.phase, s.bout_cap,
                 s.first_defense_completed, s.winner, s.done, s.current_player))


def engine_section(n_games: int = 2000) -> dict:
    h = hashlib.sha256()
    steps = 0
    winners = [0, 0, 0]
    for seed in range(n_games):
        rng = random.Random(seed)
        g = FastGame(seed=seed)
        while not g.state.done:
            s = g.state
            mask = g.legal_mask()
            h.update(state_repr(s).encode())
            h.update(repr(g.get_legal_actions()).encode())
            h.update(mask.tobytes())
            h.update(encode_observation(s, 0).tobytes())
            h.update(encode_observation(s, 1).tobytes())
            action = rng.choice([int(a) for a in np.flatnonzero(mask)])
            h.update(str(action).encode())
            g.step(action)
            steps += 1
        h.update(state_repr(g.state).encode())
        winners[g.state.winner] += 1
    return {"games": n_games, "steps": steps, "winners_p0_p1_draw": winners, "sha256": h.hexdigest()}


def solver_section(n_positions: int = 500, node_limit: int = 200_000) -> dict:
    """Positions reached by SimpleAgent with 30% random moves, at talon exhaustion."""
    simple = SimpleAgent()
    rows = []
    seed = 0
    while len(rows) < n_positions:
        rng = random.Random(seed)
        g = FastGame(seed=seed)
        while not g.state.done and g.state.deck:
            if rng.random() < 0.3:
                g.step(rng.choice([int(a) for a in np.flatnonzero(g.legal_mask())]))
            else:
                g.step(simple.act(g, g.state.current_player))
        seed += 1
        if g.state.done:
            continue
        st = state_from_game(g.state)
        row = [seed - 1]
        for cls in (Solver, FastSolver):
            sv = cls(g.state.trump_suit, node_limit)
            try:
                row += [int(sv.value(st)), int(sv.nodes)]
            except TimeoutError:
                row += ["timeout", int(sv.nodes)]
        rows.append(row)
    py = [r[1] for r in rows]
    nb = [r[3] for r in rows]
    both = [(a, b) for a, b in zip(py, nb) if a != "timeout" and b != "timeout"]
    return {
        "positions": len(rows),
        "seeds_used": seed,
        "python_values_win_draw_loss_timeout": [py.count(1), py.count(0), py.count(-1), py.count("timeout")],
        "numba_values_win_draw_loss_timeout": [nb.count(1), nb.count(0), nb.count(-1), nb.count("timeout")],
        "solvers_agree_where_both_solved": all(a == b for a, b in both),
        "python_nodes_total": sum(r[2] for r in rows),
        "numba_nodes_total": sum(r[4] for r in rows),
        "sha256": hashlib.sha256(repr(rows).encode()).hexdigest(),
    }


class Recorded:
    """Agent wrapper that hashes every (player, action) the agent chooses."""

    def __init__(self, agent, h):
        self.agent, self.h = agent, h

    def reset(self, seed: int) -> None:
        self.agent.reset(seed)

    def act(self, game, player: int) -> int:
        a = self.agent.act(game, player)
        self.h.update(f"{player}:{a};".encode())
        return a


def eval_section(spec_a: str, spec_b: str, n_deals: int, seed0: int) -> dict:
    h = hashlib.sha256()
    a, b = make_agent(spec_a), make_agent(spec_b)
    res = evaluate(Recorded(a, h), Recorded(b, h), n_deals, seed0)
    res.update(agent_a=spec_a, agent_b=spec_b, solver_fallbacks_a=getattr(a, "timeouts", None),
               solver_fallbacks_b=getattr(b, "timeouts", None), actions_sha256=h.hexdigest())
    return res


def train_section(**kwargs) -> dict:
    """Run train() and hash the loss sequence, the final weights and the log."""
    torch.manual_seed(0)
    losses = hashlib.sha256()
    n_updates = 0
    original = DQNAgent.update

    def recording_update(self, batch):
        nonlocal n_updates
        loss = original(self, batch)
        losses.update(repr(loss).encode())
        n_updates += 1
        return loss

    DQNAgent.update = recording_update
    try:
        with tempfile.TemporaryDirectory() as out:
            res = train(out=out, **kwargs)
            weights = hashlib.sha256()
            ck = torch.load(os.path.join(out, "last.pt"), map_location="cpu")
            for k in sorted(ck["state_dict"]):
                weights.update(k.encode())
                weights.update(ck["state_dict"][k].numpy().tobytes())
            log = [r[:-1] for r in csv.reader(open(os.path.join(out, "train_log.csv")))]  # drop seconds
            saved = sorted(os.listdir(out))
    finally:
        DQNAgent.update = original
    res.pop("seconds")
    res["evals"] = [r[:-1] for r in res["evals"]]
    return {"result": res, "train_log": log, "files": saved, "updates": n_updates,
            "losses_sha256": losses.hexdigest(), "weights_sha256": weights.hexdigest()}


def snapshot() -> dict:
    torch.set_num_threads(1)
    out = {}

    def section(name, fn, *args, **kwargs):
        print(f"[{name}] ...", flush=True)
        out[name] = fn(*args, **kwargs)
        print(f"[{name}] {json.dumps(out[name])}", flush=True)

    section("engine", engine_section)
    section("solvers", solver_section)
    section("eval_eg", eval_section, "simple+eg", "simple", 200, 0)
    if os.path.exists(CHECKPOINT):
        section("eval_B", eval_section, f"dqn:{CHECKPOINT}+egfast", "simple+egfast", 50, 100000)
    else:
        out["eval_B"] = f"skipped: {CHECKPOINT} not found"
    section("train_simple", train_section, num_episodes=300, opponent="simple", seed=0,
            eval_every=150, eval_deals=20)
    section("train_h2", train_section, num_episodes=300, opponent="simple+eg", seed=1,
            endgame="solver", eg_node_limit=200_000, eval_every=300, eval_deals=10)
    section("train_self", train_section, num_episodes=300, opponent="self", seed=2,
            self_refresh=100, eval_every=300, eval_deals=10)
    section("train_random", train_section, num_episodes=300, opponent="random", seed=3)
    return json.loads(json.dumps(out))  # normalise tuples etc. the way the file stores them


if __name__ == "__main__":
    snap = snapshot()
    if "--write" in sys.argv:
        os.makedirs(os.path.dirname(REF), exist_ok=True)
        json.dump(snap, open(REF, "w"), indent=1)
        print("reference written to", REF)
        sys.exit(0)
    ref = json.load(open(REF))
    bad = [k for k in sorted(set(ref) | set(snap)) if ref.get(k) != snap.get(k)]
    for k in bad:
        print(f"DIFFERENT {k}:\n  reference {json.dumps(ref.get(k))}\n  now       {json.dumps(snap.get(k))}")
    print("SNAPSHOT DIFFERS" if bad else "SNAPSHOT IDENTICAL")
    sys.exit(1 if bad else 0)
