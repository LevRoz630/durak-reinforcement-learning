# Learner comparison: state

## Stage
Stage 1/2: runner and learners written and committed (52bc36f); longer smoke tests running for throughput. Run 1 started 2026-12-08 08:57 UTC.

## Done so far
- Stage 0: on research/simplify, pytest 32 passed (runs/learners_stage0/pytest.log) and scripts/check_behaviour.py printed SNAPSHOT IDENTICAL (runs/learners_stage0/check.log). Branch research/learners created from research/simplify.
- Batched runner src/training/runner.py (play_games, evaluate_batch, BatchSimple, encode_batch); test/test_runner.py checks game-by-game equality with the unbatched code (SimpleAgent vs SimpleAgent, fixed greedy network vs SimpleAgent via evaluate()), observation/mask equality, recorded trajectories.
- Learners: src/training/dqn_control.py, dmc.py, ppo.py, bc.py (+ PPO fine-tune = learner "bcppo"), nfsp.py; driver common.run_training; CLI training/learn.py.
- First smoke tests (runs/smoke_*): all five run and their scores against SimpleAgent rise (PPO 0.02 -> 0.27 in 3000 games, DMC 0.02 -> 0.22-0.25 in 3000, NFSP 0.0 -> 0.09 in 5000, DQN 0 -> 0.04 at 1760 games with epsilon still 0.7, clone 0.4975 with 3000 SimpleAgent games).
- Rough throughput under load (games/s per process, training only): PPO ~145, DMC ~310, BC+PPO ~200, NFSP ~60, DQN ~23 (gradient steps dominate: 0.5 per agent decision).

## Running jobs (command, pid, run folder, expected finish)
- smoke2: `python -m training.learn --learner {dqn 10000, nfsp 20000, ppo 30000} --seed 1 --eval-deals 300 --out runs/smoke2_<L>` started 09:08, expected done by ~09:20. (pid files are off by one because of setsid; find with `ps aux | grep training.learn`.)

## Next action
Collect smoke2 throughput (train_seconds column in runs/smoke2_*/train_log.csv), run smoke2 for dmc and bcppo, size the budget, write and commit preregistration.md, write launcher (queue of 15 runs in rounds, max 3 at once), start main runs.

## Decisions (with reasons)
- Base branch research/simplify: tests and behaviour snapshot both passed.
- All learners use the DQN control's body (2 hidden layers of 256, ReLU) and the same 229-dim observation and 38-action mask. Reason: the comparison should be about the learning algorithm, not network size; the CPU budget also rules out DouZero's 6x512 network.
- PPO self-play against the current policy in both seats (no snapshot pool). Reason: PPO is on-policy, so both seats' data is usable (twice the data per game); snapshot opponents would make half of each game off-policy. Risk: cycling, visible in the curve.
- Clone then RL: RL algorithm is PPO (the cloned policy network carries over directly, with a value head pretrained on the clone data's outcomes), self-play exactly as the PPO learner, so the only difference between the two is the initialisation. 5000 SimpleAgent games for cloning (3000 already gave 0.4975 against SimpleAgent); they count toward the budget.
- DMC: Q(s,a) with one-hot action input, Monte Carlo outcome targets, epsilon 0.01 self-play (DouZero), RMSprop lr 1e-4 as DouZero; no LSTM history (shared observation has none).
- NFSP: shared networks for both seats (symmetric game), eta 0.1, reservoir 1M (2M does not fit in 1 GB; obs stored exactly as uint8), one RL and one SL step per 64 transitions (paper: 2 per 128), Adam (RL 2.5e-4 like the control, SL 1e-4). Evaluated: average policy, sampled.
- DQN control: last night's hyperparameters unchanged (ratio 0.5 gradient steps of batch 64 per agent decision); games played 32 at a time with the current network, so the acting network is up to 32 games stale.
- Stochastic policies (PPO, BC+PPO, NFSP average policy) are evaluated as they are, by sampling (fixed sampling seed per evaluation); DQN and DMC greedy.

## Time check
- Stage targets: Stage 1 done by ~12:00 UTC; main runs start by 16:00 UTC; all runs finish by 05:00 UTC; DONE by 06:40 UTC.
- 09:10: Stage 1 essentially done (well ahead). Stage 2 smoke tests in progress.
