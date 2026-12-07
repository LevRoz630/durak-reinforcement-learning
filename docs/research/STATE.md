# Overnight research state

## Stage
Stage 1 code done (fuzz 100k running). Stage 2 in progress (DQN baseline runs training). Stage 3 literature search running as a background subagent in run 1 (may die with the run; check whether docs/research/search-log.md and literature-map.md exist and are complete).

## Done so far
- uv venv (.venv, Python 3.12, CPU torch, numba, pytest, pypdf, scipy). `.venv/`, `runs/` ignored.
- Engine rewritten (`src/engine/fast_game_state.py`): bout cap fixed at bout start, pick-up throw-ins (phase PICKUP), draws, known-card tracking, face-up trump. Rules in `docs/rules.md`.
- Observation rewritten (229 dims, `src/engine/obs_encode.py`): adds opponent known cards, talon size, face-up trump card, phase incl. PICKUP, remaining bout cap.
- Fuzz with independent legality oracle: `src/engine/fuzz.py`. Legacy lock-step comparison: `src/engine/compare_legacy.py` -> `results/legacy_compare.json` (3000 games, 0 unexplained mismatches; differences listed in docs/rules.md).
- Speed: `results/engine_speed.json` (1237 random games/s engine only, 468/s with observation encoding, single process). No njit port needed: DQN updates dominate (~25 training episodes/s).
- Tests: 29 pass (`pytest`).
- Stage 2: agents `src/evaluation/agents.py` (RandomAgent, SimpleAgent), seat-swapped harness `src/evaluation/evaluate.py`, baselines `results/baselines/*.json` (5000 deals each): random vs simple score 0.0169 [0.0144, 0.0193] (report: ~1%). simple vs simple draw rate 3.96%.
- DQN: double DQN, masked targets, Huber, checkpoints, periodic eval vs simple (`src/training/train.py`).
- Launcher: `scripts/launch.sh NAME CMD...` writes the real pid (plain `setsid nohup ... & echo $!` records the wrong pid because setsid forks).

## Running jobs
- fuzz 100k: `python -m engine.fuzz 100000 0`, pid 10319, runs/fuzz100k/log (prints one dict at the end), expected ~22:00 UTC. When done: copy result to results/fuzz100k.json and commit.
- DQN vs simple seed 0: pid 13670, runs/dqn_simple_s0 (train_log.csv, best.pt, last.pt), 30k episodes, expected ~22:00 UTC.
- DQN self-play seed 0: pid 13711, runs/dqn_self_s0, 30k episodes, expected ~22:00 UTC.

## Next action
1. Collect fuzz result. 2. When DQN runs finish, evaluate best.pt vs simple and random with 2000 deals (`python -m evaluation.evaluate dqn:runs/.../best.pt simple 2000 0 results/...json`). 3. Stage 3/4: literature map + hypotheses. Candidate hypotheses: first-attacker advantage and draw rate under the pagat rules; value of public information (known picked-up cards) for learned agents; endgame (empty talon = perfect information) solvability and how much of the gap to SimpleAgent is endgame play.

## Decisions (with reasons)
- Engine stays pure Python on Python ints with precomputed tables. Reason: numpy int8 scalar arithmetic was slower; DQN updates dominate cost.
- Rules from pagat (see docs/rules.md): cap min(6, defender hand at bout start); no first-bout 5 limit (pagat: only >3 players); draws per pagat; no trump-6 exchange; one card at a time; lowest trump leads every game.
- SimpleAgent = lowest legal card, key (is_trump, rank, suit); only stops/picks up when no card is playable (so it always throws in, always beats, always adds after a pick-up). Reason: the report defines it as "choosing the lowest valued card possible to play".
- Evaluation score: win 1, draw 0.5, loss 0; CI over per-deal pair means (normal approx). Final eval seeds start at 0; in-training eval seeds start at 10^6.
- DQN choices (former TODO(human)): MLP 2x256 ReLU; lr 2.5e-4; gamma 0.99; Huber; grad clip 10; double DQN with masked next-state argmax; batch 64; train every 2 steps; target sync every 2000 steps; epsilon linear 1.0 -> 0.05 over first 40% of episodes. Draw reward 0.
- Agent seat randomized each training episode.
- No Co-Authored-By trailer on commits (task file instruction). Push to origin is refused (403); commits stay local for collection.

## Time check
21:23 UTC (box clock). Stage 1 nearly done (target 00:00). Stage 2 target 01:00.
