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

- 11:40 (run 3): exploratory NFSP diagnostic (scripts/nfsp_diagnostic.py, results/learners/exploratory/): at 400k games, NFSP s1 average policy sampled 0.214, average greedy 0.434, best-response Q greedy 0.557. Paragraph added to findings.md (marked exploratory).

- 15:35 (run 9): fixed overlapping curve end labels in analyze_learners.py (2ca0ed6); draft MORNING-REPORT.md from seeds 1-2 (fallback; final run rewrites it with all seeds and the 'unfinished' section).

- 17:15 (run 10): dqn_s1 done (final 0.503 [0.488, 0.519]; curve peaked 0.597 at 340k, fell to 0.47-0.49 at 380-400k). Collected (994c016); findings.md interim DQN paragraph and MORNING-REPORT draft updated. nfsp_s3 started 17:10 (pid 391934).

- 19:00 (run 11): dqn_s2 done (final 0.517 [0.502, 0.533]; curve 0.43-0.48 from 180k to 380k, last point 0.54, so no late dip). Collected; findings.md and MORNING-REPORT updated. ppo_s3 started 18:54 (pid 399613).

- 19:15 (run 11): nfsp_s3 done (final 0.264 [0.250, 0.277]). Diagnostic run (results/learners/exploratory/nfsp_s3_components_*.json: at 400k avg sampled 0.274, avg greedy 0.437, BR greedy 0.551). Collected; findings.md exploratory paragraph and MORNING-REPORT updated. dmc_s3 started 19:06 (pid 400413).

- 19:31 (run 11): ppo_s3 done (final 0.704 [0.689, 0.718]). Collected, findings/MORNING-REPORT updated. bcppo_s3 started 19:29 (pid 401936, ~20:05).

- 19:33 (run 11): dmc_s3 done (final 0.573 [0.558, 0.588]). Collected, findings/MORNING-REPORT updated. 13 of 15 done; left: bcppo_s3 (~20:05), dqn_s3 (~22:30).

- 20:04 (run 11): bcppo_s3 done (final 0.698 [0.684, 0.712]). Collected, findings/MORNING-REPORT result lines updated. 14 of 15 done; only dqn_s3 left (240k at 19:31, ~22:30). Queue process will exit after it.

- 20:07 (run 12): findings.md rewritten to final three-seed form (9d9ae60): Results table + per-learner sections, Exploratory NFSP, Comparison, Limitations. DQN seed 3 entries marked '(pending)' (grep for 'pending'). MORNING-REPORT draft updated likewise (d7cdb2e).

## Running jobs (command, pid, run folder, expected finish)
- Queue: `setsid nohup .venv/bin/python scripts/run_queue.py 400000 3 > runs/queue/log`, pid in runs/queue/pid (296644). It launches `nice -n 10 .venv/bin/python -m training.learn --learner L --seed S --budget 400000 --bc-games 5000 --eval-deals 500 --final-deals 2000 --out runs/main_L_sS` in order seed 1 (dqn, nfsp, ppo, dmc, bcppo), then seed 2, then seed 3, max 3 at once; each run's pid in runs/main_L_sS/pid; a run is done when final_eval.json exists. Restart-safe (skips done runs, leaves alive ones). To stop launching new runs: touch runs/queue/STOP.
- Started 09:16: main_dqn_s1 (pid 296651), main_nfsp_s1 (296721). 09:35-10:00 main_dmc_s1 done (final eval written, pipeline verified end to end). 10:00 main_ppo_s1 rerun started (pid 355274), done 10:36 (final 0.709, collected and committed). 10:36 main_bcppo_s1 started (pid 357907), done 11:13. nfsp_s1 done 11:24. 11:13 main_dqn_s2 started (pid 361365), 11:24 main_nfsp_s2 started (pid 362101), done 13:22 (final 0.208; collected, diagnostic done, committed 68c917f). 13:22 main_ppo_s2 started (pid 371848), done 13:57 (collected). 13:57 main_dmc_s2 started (pid 376049), done 14:22 (final 0.601, collected). 14:22 main_bcppo_s2 started (pid 377834), done 14:58 (final 0.705, collected, committed). 14:58 main_dqn_s3 started (pid 381077, ~15 g/s, expected ~22:30). 17:10 dqn_s1 done (0.503), main_nfsp_s3 started (pid 391934, ~2 h, ~19:15). 18:54 dqn_s2 done (0.517), main_ppo_s3 started (pid 399613, ~19:30). 19:06 nfsp_s3 done (0.264), main_dmc_s3 started (pid 400413, ~19:35). 19:29 ppo_s3 done (0.704), main_bcppo_s3 started (pid 401936, ~20:05). Queue has launched all 15. 19:31 dmc_s3 done (0.573). 20:04 bcppo_s3 done (0.698). Only dqn_s3 still running. Queue next: ppo_s3, dmc_s3, bcppo_s3 (~40 min each) as dqn_s2 (~19:00) and nfsp_s3 (~19:10) free slots.
- At 10:00: dqn_s1 at 40k games (~22 g/s, so ~4.7 h more, done ~14:45); nfsp_s1 at 120k (~55 g/s, done ~11:25).
- Expected: dqn runs ~5.6 h each at 20 g/s, others 0.4-1.5 h. Whole queue ~10.5 h of wall time if speeds hold, so roughly 20:00-02:00 UTC.

## Next action
Only dqn_s3 is running (pid 381077; 380k at ~22:05, ~24 min per 20k, final eval ~22:30-22:45). If it is not done when the run starts, wait for runs/main_dqn_s3/final_eval.json (Monitor with an until-loop). When final_eval.json exists in runs/main_dqn_s3: (1) `.venv/bin/python scripts/analyze_learners.py --collect`; (2) in findings.md replace every '(pending)' (grep -n pending): line 3 status line (delete it), table row (seed 3 score+CI, mean, mean AUC from summary.json, verdict stays 'not decided' unless rule changes, check), DQN section final-score sentence and curve end of seed 3 (400k point; 320k-380k already written, from results/learners/dqn_s3/train_log.csv), Comparison '(seed 3 pending)', DQN games-to-0.5 for seed 3 in 'Which learned fastest', AUC text; (3) MORNING-REPORT.md: remove DRAFT line, fill seed 3, write 'What was left unfinished' (no main run unfinished; NFSP component check is exploratory; no exploitability eval; PPO greedy eval not done); (4) look at refreshed figures; (5) commit, stop queue if alive (touch runs/queue/STOP), touch docs/research/learners/DONE, commit.
If dqn_s3 fails: read runs/main_dqn_s3/log; rerun only if before ~23:00; otherwise report 2 DQN seeds and record why.

## Decisions (with reasons)
- Run 3: exploratory NFSP component diagnostic (average sampled / average greedy / best-response greedy, 1000 deals from seed 2*10^6, disjoint from curve and final deals). Reason: NFSP s1 scored 0.22, and the write-up needs to say whether NFSP learned nothing or whether its average policy lags its best response. Not a new learner, opponent or experiment: it re-evaluates NFSP's own components; labelled exploratory, preregistration untouched. No code bug found in nfsp.py on review.
- Base branch research/simplify: tests and behaviour snapshot both passed.
- All learners use the DQN control's body (2 hidden layers of 256, ReLU) and the same 229-dim observation and 38-action mask. Reason: the comparison should be about the learning algorithm, not network size; the CPU budget also rules out DouZero's 6x512 network.
- PPO self-play against the current policy in both seats (no snapshot pool). Reason: PPO is on-policy, so both seats' data is usable (twice the data per game); snapshot opponents would make half of each game off-policy. Risk: cycling, visible in the curve.
- Clone then RL: RL algorithm is PPO (the cloned policy network carries over directly, with a value head pretrained on the clone data's outcomes), self-play exactly as the PPO learner, so the only difference between the two is the initialisation. 5000 SimpleAgent games for cloning (3000 already gave 0.4975 against SimpleAgent); they count toward the budget.
- DMC: Q(s,a) with one-hot action input, Monte Carlo outcome targets, epsilon 0.01 self-play (DouZero), RMSprop lr 1e-4 as DouZero; no LSTM history (shared observation has none).
- NFSP: shared networks for both seats (symmetric game), eta 0.1, reservoir 1M (2M does not fit in 1 GB; obs stored exactly as uint8), one RL and one SL step per 64 transitions (paper: 2 per 128), Adam (RL 2.5e-4 like the control, SL 1e-4). Evaluated: average policy, sampled.
- DQN control: last night's hyperparameters unchanged (ratio 0.5 gradient steps of batch 64 per agent decision); games played 32 at a time with the current network, so the acting network is up to 32 games stale.
- Stochastic policies (PPO, BC+PPO, NFSP average policy) are evaluated as they are, by sampling (fixed sampling seed per evaluation); DQN and DMC greedy.

## Time check
- 22:12 (run 15): dqn_s3 at 380k, alive; waiting for final_eval.json (expected ~22:35-22:50), then finish per Next action.
- 22:10 (run 14): dqn_s3 at 380k (curve 0.42; 320k-380k: 0.41, 0.44, 0.36, 0.42), final eval expected ~22:35-22:50. Interim collect committed; findings.md seed 3 curve sentence goes to 380k (pending: 400k point and final score).
- 20:40 (run 14): 14 of 15 done; dqn_s3 at 300k (0.44, checkpoint ~20:30, ~24 min per 20k), final eval expected ~22:30-22:45, after run 14 ends (22:17). Interim collect committed; findings.md seed 3 curve sentence now goes to 300k (pending from 320k).
- 20:25 (run 13): 14 of 15 done; dqn_s3 at 280k (0.41, checkpoint 20:06, ~24 min per 20k), final eval expected ~22:30-22:45, after run 13 ends. Interim collect committed; findings.md DQN seed 3 curve sentence now goes to 280k (pending from 300k). Nothing else to do until it finishes.
- 20:08 (run 12): 14 of 15 done; dqn_s3 at 260k (0.37; 260k checkpoint written 19:43, ~24 min per 20k), final ~22:35-22:50. Write-up done except DQN seed 3. Well ahead of 05:00.
- 20:05 (run 11): 14 of 15 done. dqn_s3 at 240k (score 0.36), final eval ~22:30. Well ahead of 05:00; write-up can start now.
- 18:32 (run 11): 10 of 15 done, all three jobs alive. dqn_s2 380k at 18:29 (final ~19:00), nfsp_s3 280k (~19:15), dqn_s3 180k at 18:08 (~23 min per 20k, so ~22:30). On track for 05:00. (The run-10 entry labelled 18:30 was written at about 18:00.)
- 18:30 (run 10): 10 of 15 done, all three jobs alive. dqn_s2 380k (curve 0.48; final eval ~18:55), nfsp_s3 260k (~19:10), dqn_s3 180k (0.40; ~13 g/s, so ~23:00-23:30). ppo/dmc/bcppo s3 start ~19:00-19:10, done by ~21:30. On track for 05:00.
- 17:15 (run 10): 10 of 15 done. dqn_s2 300k (~19:00), dqn_s3 ~140k (~22:30), nfsp_s3 started 17:10 (~19:10); then ppo/dmc/bcppo s3 (~21:30). On track for 05:00.
- 16:50 (run 9): 9 of 15 done. dqn_s1 360k at ~16:20 (~25 min per 20k, so final eval written ~17:10-17:15, after run 9 ends), dqn_s2 280k (~19:00), dqn_s3 ~60k. Interim collect committed. On track for 05:00.
- 15:35 (run 9): 9 of 15 done. dqn_s1 320k (~14 g/s, done ~17:10), dqn_s2 220k (~18:45), dqn_s3 40k (~22:30). On track for 05:00.
- 15:20 (run 8): 9 of 15 done. dqn_s1 300k (~13.6 g/s, done ~17:20), dqn_s2 220k (~15 g/s, ~18:45), dqn_s3 20k (~19 g/s, ~21:30-22:30). nfsp_s3 starts when dqn_s1 frees. On track for 05:00.
- 15:10 (run 7): 9 of 15 done. dqn_s1 280k (~13.5 g/s, done ~17:30), dqn_s2 200k (~15 g/s, ~18:45), dqn_s3 just started (~22:30-23:00). nfsp_s3 starts when dqn_s1 frees (~17:30, done ~19:30), ppo/dmc/bcppo s3 after (done by ~21:30). Interim collect committed (b5a9a84). On track for 05:00.
- 15:05 (run 6): 9 of 15 done (bcppo_s2 0.705). Running: dqn_s1 280k, dqn_s2 200k, dqn_s3 started 14:58. Estimate: dqn_s1 ~17:15, dqn_s2 ~18:45, nfsp_s3 ~17:15-19:15, ppo/dmc/bcppo s3 by ~21:00, dqn_s3 ~22:30. On track for 05:00.
- 14:25 (run 6): 8 of 15 done, all three jobs alive (dqn_s1 260k, dqn_s2 160k, bcppo_s2 12k). Waiting for bcppo_s2 (~15:00) to collect it.
- 14:25 (run 5): 8 of 15 done (ppo_s2 0.693, dmc_s2 0.601 collected and committed). dqn_s1 at 260k (~15 g/s, done ~17:00), dqn_s2 at 160k (done ~19:00). bcppo_s2 next (~15:00), then dqn_s3 (~15:00 to ~23:00). On track for 05:00.
- 13:30 (run 5): 6 of 15 done (nfsp_s2 0.208). Running: dqn_s1 at ~220k (~14 g/s, done ~17:00), dqn_s2 at ~120k (done ~19:00), ppo_s2 (started 13:22, ~14:00). Then dmc_s2, bcppo_s2 (~15:10), dqn_s3 from ~15:10 (done ~23:00-00:00), nfsp_s3 when dqn_s1 frees (~17:00-19:00), then ppo/dmc/bcppo s3. All expected by ~00:00, before 05:00.
- 12:42 (run 4): still 5 of 15 done. dqn_s1 at 180k (score 0.48), dqn_s2 at 80k, nfsp_s2 at 260k (expected done ~13:35, after this run ends, so the nfsp_s2 diagnostic is for run 5). Interim logs collected and committed. On track.
- 11:50 (run 4): 5 of 15 done. dqn_s1 at 120k (~14 g/s, ~17:15), dqn_s2 at 20k (~12 g/s, ~20:30), nfsp_s2 at 60k (~60 g/s, ~13:15). Seed 3 queue order starts with dqn_s3 (after bcppo_s2, ~15:00, so ~23:00). All runs expected by ~23:30, well before 05:00. Added interim seed-1 results subsection to findings.md (fallback write-up).
- 11:45 (run 3): 5 of 15 done. Running: dqn_s1 at 120k (16 g/s, ~16:30), dqn_s2 at 12k (~18:30), nfsp_s2 just started (~13:30). Queue order next: ppo_s2, dmc_s2, bcppo_s2 (~40 min each), then seed 3. dqn runs are the bottleneck (~7 h each); dqn_s3 starts after nfsp_s2/ppo/dmc/bcppo s2 free a slot (~15:30), ends ~22:30. On track for 05:00.
- Stage targets: Stage 1 by ~12:00 UTC; main runs start by 16:00 UTC; all runs finish by 05:00 UTC; DONE by 06:40 UTC.
- 11:25 (run 2): 4 of 15 done (dmc, ppo, bcppo, nfsp seed 1; collected and committed). Running: dqn_s1 at 120k (~16 g/s, done ~16:30), dqn_s2 (done ~16:30), nfsp_s2 (done ~13:30). Then ppo/dmc/bcppo s2 (~40 min each), seed 3 from ~15:00; dqn_s3 starts when a dqn slot frees (~16:30), so last run ends ~22:00. On track.
- 10:40 (run 2): 2 of 15 done (dmc_s1, ppo_s1). nfsp_s1 at 240k, expected ~11:25; dqn_s1 at 80k (~17 g/s, so ~5 h more, ~16:00). Fixed analyze_learners.py crash on a just-started run folder without train_log.csv.
- 10:05 (run 2): queue, dqn_s1 (40k), nfsp_s1 (140k), ppo_s1 (20k) alive; RSS ~0.8 GB each for dqn/nfsp (buffers already full, so stable). Plan for run 2: wait for ppo_s1 and nfsp_s1, collect, commit.
- 10:03: 1 of 15 runs done; queue on track (estimate all done ~20:00-01:00 UTC).
- 09:17: Stages 1-2 done, main runs started (well ahead of 16:00).
