# Learner comparison: state

## Stage
Stage 3: main runs running (queue started 09:16 UTC 8 Dec). Preregistration committed in 58a8408 (09:16:01), before the first run started.

## Done so far
- Stage 0: on research/simplify, pytest 32 passed (runs/learners_stage0/pytest.log) and scripts/check_behaviour.py printed SNAPSHOT IDENTICAL (runs/learners_stage0/check.log). Branch research/learners created from research/simplify.
- Stage 1: batched runner src/training/runner.py (play_games, evaluate_batch, BatchSimple, encode_batch); test/test_runner.py checks game-by-game equality with the unbatched code (SimpleAgent vs SimpleAgent, fixed greedy network vs SimpleAgent through evaluation.evaluate), observation and mask equality, recorded trajectories. Throughput of play only: SimpleAgent vs SimpleAgent 800 g/s batched vs 630 unbatched; network vs SimpleAgent 820 g/s batched vs 135 unbatched.
- Stage 2: learners src/training/dqn_control.py, dmc.py, ppo.py, bc.py (+ PPO fine-tune = learner "bcppo"), nfsp.py; driver common.run_training (checkpoints + eval); CLI training/learn.py (incl. final 2000-deal eval -> final_eval.json).
- Smoke tests (runs/smoke_*, runs/smoke2_*, 3 processes at once): DQN 20 g/s (score 0.15 at 4.5k games, epsilon still high), NFSP ~70 g/s (0.17 at 20k), PPO ~160 g/s (0.45 at 30k), DMC ~290 g/s (0.31 at 36k), BC+PPO ~220 g/s (clone 0.4975 from 3000 games; 0.58 at 28k).
- Analysis script scripts/analyze_learners.py (--collect copies runs/main_* logs to results/learners/, writes summary.md/json and figures; palette validated with the dataviz validator). Draft findings.md with the 'how each learner learns' sections (no numbers yet).
- Stage 3: preregistration docs/research/learners/preregistration.md (400,000 games per run, seeds 1-3 in rounds, curve 500 deals from seed 10^6, final 2000 deals seeds 0-1999), amendment 1 is clerical (write time). Queue scripts/run_queue.py started.

- 09:35 PPO seed 1 crashed at ~180k games (NaN from a 1-sample minibatch). Fixed in ppo.py, amendment 2 in the preregistration, crashed folder moved to runs/crashed_ppo_s1, partial log in results/learners/crashed/. Queue relaunches main_ppo_s1 when a slot frees.

## Running jobs (command, pid, run folder, expected finish)
- Queue: `setsid nohup .venv/bin/python scripts/run_queue.py 400000 3 > runs/queue/log`, pid in runs/queue/pid (296644). It launches `nice -n 10 .venv/bin/python -m training.learn --learner L --seed S --budget 400000 --bc-games 5000 --eval-deals 500 --final-deals 2000 --out runs/main_L_sS` in order seed 1 (dqn, nfsp, ppo, dmc, bcppo), then seed 2, then seed 3, max 3 at once; each run's pid in runs/main_L_sS/pid; a run is done when final_eval.json exists. Restart-safe (skips done runs, leaves alive ones). To stop launching new runs: touch runs/queue/STOP.
- Started 09:16: main_dqn_s1 (pid 296651), main_nfsp_s1 (296721). 09:35-10:00 main_dmc_s1 done (final eval written, pipeline verified end to end). 10:00 main_ppo_s1 rerun started (pid 355274), done 10:36 (final 0.709, collected and committed). 10:36 main_bcppo_s1 started (pid 357907), done 11:13. nfsp_s1 done 11:24. 11:13 main_dqn_s2 started (pid 361365), 11:24 main_nfsp_s2 started (pid 362101).
- At 10:00: dqn_s1 at 40k games (~22 g/s, so ~4.7 h more, done ~14:45); nfsp_s1 at 120k (~55 g/s, done ~11:25).
- Expected: dqn runs ~5.6 h each at 20 g/s, others 0.4-1.5 h. Whole queue ~10.5 h of wall time if speeds hold, so roughly 20:00-02:00 UTC.

## Next action
Every run: check runs/queue/log and the runs (tail runs/main_*/train_log.csv, ps). Copy finished runs' train_log.csv, final_eval.json, config.json to results/learners/<learner>_s<seed>/ and commit. To collect and analyse: `.venv/bin/python scripts/analyze_learners.py --collect`, then commit results/learners. When all 15 runs are done (or by ~05:00 UTC), fill the Results, Comparison, Limitations sections of findings.md from results/learners/summary.md, then MORNING-REPORT.md and DONE. If a run fails (queue log says failed): read its log, fix, record the decision, delete its folder so the queue relaunches it (restart the queue if it has exited).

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
- Stage targets: Stage 1 by ~12:00 UTC; main runs start by 16:00 UTC; all runs finish by 05:00 UTC; DONE by 06:40 UTC.
- 11:25 (run 2): 4 of 15 done (dmc, ppo, bcppo, nfsp seed 1; collected and committed). Running: dqn_s1 at 120k (~16 g/s, done ~16:30), dqn_s2 (done ~16:30), nfsp_s2 (done ~13:30). Then ppo/dmc/bcppo s2 (~40 min each), seed 3 from ~15:00; dqn_s3 starts when a dqn slot frees (~16:30), so last run ends ~22:00. On track.
- 10:40 (run 2): 2 of 15 done (dmc_s1, ppo_s1). nfsp_s1 at 240k, expected ~11:25; dqn_s1 at 80k (~17 g/s, so ~5 h more, ~16:00). Fixed analyze_learners.py crash on a just-started run folder without train_log.csv.
- 10:05 (run 2): queue, dqn_s1 (40k), nfsp_s1 (140k), ppo_s1 (20k) alive; RSS ~0.8 GB each for dqn/nfsp (buffers already full, so stable). Plan for run 2: wait for ppo_s1 and nfsp_s1, collect, commit.
- 10:03: 1 of 15 runs done; queue on track (estimate all done ~20:00-01:00 UTC).
- 09:17: Stages 1-2 done, main runs started (well ahead of 16:00).
