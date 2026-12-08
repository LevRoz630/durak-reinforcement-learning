# Overnight research state

## Stage
Stage 1 done. Stage 2 done (one DQN seed; seeds 1-2 running for completeness). Stage 3 done (literature map + targeted search). Stage 4: H1 chosen as the gap; preregistration Part A committed; A1 DONE (H1a supported), A2 DONE (H1b supported). Stage 5 Part B (H2) preregistered (amendment 1, committed ~22:22 UTC); seeds 1, 2, 3 RUNNING.

## Done so far
- Stage 1 (done 21:26 UTC): engine rewrite (`src/engine/fast_game_state.py`, rules in `docs/rules.md`), observation (229 dims), fuzz 100,000 games with independent oracle (`results/fuzz100k.txt`), legacy comparison (`results/legacy_compare.json`), speed (`results/engine_speed.json`: 1237 games/s engine only). 31 tests pass.
- Stage 2: RandomAgent, SimpleAgent, seat-swapped harness (`src/evaluation/`). Baselines `results/baselines/*.json` (random vs simple 0.0169 [0.0144, 0.0193]). Full-game DQN seed 0 trained 30k episodes vs simple: best.pt scores 0.222 [0.209, 0.235] vs simple over 2000 deals (`results/dqn_baseline/dqn_simple_s0_best_vs_simple.json`): does NOT clear the bar. Self-play DQN seed 0 collapsed (0.0 vs simple at 6k episodes), stopped (`results/dqn_baseline/dqn_self_s0_train_log_stopped.csv`).
- Stage 3: `docs/research/search-log.md` (S0-S80), `docs/research/literature-map.md` incl. section "Targeted search: endgame determination (H1/H2)". Verdict: (a) fraction decided at talon exhaustion = gap confirmed; (b) gain from exact endgame play = partly covered (CS229 handicapped agent, larsenbier MCTS 100 games); (c) learned midgame with exact endgame = gap confirmed. Zarlykov 2023 thesis: determinised MCTS beats lowest-card 76-85%, so "beating SimpleAgent" by itself is NOT new.
- Exact endgame solver `src/engine/endgame.py` (Python, verified vs engine, test/test_endgame.py). `src/engine/endgame_nb.py` = numba solver with numpy hash-table memo: ~13x faster than Python after a ~30 s JIT compile per process (cache=True segfaults, do not use). Verified equal to the Python solver (test_endgame.py::TestNumbaSolver). Agent suffix `+egfast` uses it (2M-node budget per move).
- Smoke tests for H2 training: `results/pilots/smoke_h2_*` (Python solver, 20k budget: 36% overruns) and `smoke_h2fast_*` (numba, 2M budget: 17% overruns, ~3 episodes/s under load).
- Pilots: simple+eg vs simple 500 deals 0.644 [0.624, 0.663]; endgame values simple vs simple 2000 deals: realised result = perfect-play value in 77.4% [75.6, 79.3] (flip 22.6%), attacker-at-exhaustion theoretical value W/D/L 1197/45/713, 39 over budget (`results/pilots/`).
- `docs/research/hypotheses.md` H1-H4 (statuses current as of run 10).
- `docs/research/preregistration.md` Part A committed before A1/A2 started (21:56 UTC).

## Running jobs
- h2_s1: `python -m training.train --opponent simple+eg --endgame solver --eg-node-limit 200000 --episodes 30000 --seed 1 --eval-every 2000 --eval-deals 200 --out runs/h2_s1`, started 22:22 UTC, pid in runs/h2_s1/pid.
- h2_s2: same with --seed 2 --out runs/h2_s2, started 22:25 UTC.
- h2_s3: same with --seed 3 --out runs/h2_s3, started 22:39 UTC.
- AMENDMENT 3 (23:25 UTC, run 3): replaces the 04:15 'cut all at largest common row' fallback. deadline_kill (scripts/deadline_kill.sh, pid runs/deadline_kill/pid, log runs/deadline_kill/log) sleeps until 04:45 UTC and then stops any h2 training still alive (guarded: only kills a pid whose cmdline contains runs/h2_s<s>). Its watcher then evaluates best.pt; report episodes reached. Projection at 23:25: s1 ~03:05, s2 ~03:15, s3 ~04:15 (s3 rows take ~2160 s; may speed up once s1/s2 evals end ~03:45).
- Progress is only visible via train_log.csv rows (one per 2000 episodes). py-spy cannot attach (ptrace denied).
- CUT APPLIED 23:16 (amendment 2): cutters cut_h2_s1..s3 (scripts/cut_h2.sh, runs/cut_h2_s*/log) kill each training run right after its 20000-episode row. Measured ~1700 s per 2000 eps => projected cut times: s1 ~03:05, s2 ~03:15, s3 ~03:25 UTC; then watchers run final evals automatically. If any seed has not reached 20000 by 04:15, cut all at the largest common row (amendment 3).
- Final eval timing test (23:20, dqn_simple_s0+egfast vs simple+egfast, 20 deals): 49 s incl ~30 s JIT => each B eval (4000 games) ~35 min => B_h2_s1..s3.json expected ~03:40-04:05 UTC. Fallback counts are per move (13/11 in 40 games), report them.
- Speed (superseded): h2_s1 row 1 (2000 eps incl. 200-deal eval) at 1374 s => 30k eps ~5.7 h => s1 ~04:05, s2 ~04:10, s3 ~04:25 UTC if rate holds.
- Watchers after_h2_s1..s3 (scripts/after_h2.sh, pids in runs/after_h2_s*/pid) wait for each training pid to exit, copy train_log/summary to results/main, then run the preregistered final eval -> results/main/B_h2_s<s>.json (log runs/after_h2_s<s>/log). Tested the eval command on 1 deal: works.
- Finished: A1, A2, dqn_simple_s0/s1, fuzz, pilots (results committed).

## Next action
1. Nothing to launch until ~03:05: all 3 slots are busy with h2_s1..s3; cutters and watchers are automatic. Each iteration: check `tail runs/h2_s*/train_log.csv`, `cat runs/cut_h2_s*/log runs/after_h2_s*/log`, and that pids are alive. If a training pid dies before 20000, its watcher evaluates best.pt anyway; note it and follow amendment-2 rule (cut all at largest common row).
2. Amendment 3 is automatic: at 04:45 deadline_kill stops any seed still training; check runs/deadline_kill/log afterwards and report episodes reached per seed.
3. When B_h2_s1..s3.json exist: `python scripts/analyze_B.py results/main/B_summary.json`, `python scripts/make_figures.py`, commit results/main/B_*, h2_s*_train_log.csv, figures. Write Part B into findings.md (verdict per preregistered rule, per-seed CIs, solver fallbacks, training curves) and update hypotheses.md H2 status.
4. When a slot frees after the B evals (~04:00): dqn_simple_s2 (secondary): `scripts/launch.sh dqn_simple_s2 python -m training.train --opponent simple --episodes 30000 --seed 2 --eval-every 2000 --out runs/dqn_simple_s2` (~30 min alone), then `python -m evaluation.evaluate dqn:runs/dqn_simple_s2/best.pt simple 2000 0 results/dqn_baseline/dqn_simple_s2_best_vs_simple.json` (check seed-1 file names in results/dqn_baseline/ and match). Skip if after 05:15.
5. By 06:40 at latest: finish findings.md, turn docs/research/MORNING-REPORT-draft.md (numbers verified against files at 23:30) into MORNING-REPORT.md (git mv; fill Part B, confidence, unfinished) (no em dashes), stop jobs, commit, touch docs/research/DONE.

## Decisions (with reasons)
- Engine pure Python on Python ints with precomputed tables. Reason: DQN updates dominate cost.
- Rules from pagat (docs/rules.md): cap min(6, defender hand at bout start); no first-bout 5 limit (pagat: only >3 players); draws per pagat; no trump-6 exchange; one card at a time; lowest trump leads every game.
- SimpleAgent = lowest legal card, key (is_trump, rank, suit); stops/picks up only when no card is playable.
- Evaluation score: win 1, draw 0.5, loss 0; CI over per-deal pair means. Final eval seeds start at 0 (baselines) or 100000 (main); in-training eval seeds >= 10^6.
- DQN choices (former TODO(human)): MLP 2x256 ReLU; lr 2.5e-4; gamma 0.99; Huber; grad clip 10; double DQN with masked next-state argmax; batch 64; train every 2 steps; target sync 2000 steps; epsilon linear 1.0 -> 0.05 over 40% of episodes; draw reward 0; agent seat random per episode.
- H2 training budget: 200k nodes for training rewards (overrun -> SimpleAgent playout), 2M per move at evaluation. Reason: smoke tests (see results/pilots) showed larger budgets too slow.
- Chosen gap: H1 (how decided is the game at talon exhaustion; value of exact endgame play) because the targeted search (S66-S80) found no work measuring it, it is answerable tonight with the exact solver, and the pilot shows a large effect. H2 added because it involves learned agents and is also a confirmed gap.
- H3 (first-attacker advantage) deprioritised: pilot effect ~1 point and veniamin-ilmer reports +1% already. H4 deprioritised: partly covered (renata-ramil).
- Launch detached jobs with `scripts/launch.sh NAME CMD...` (plain `setsid nohup ... & echo $!` records the wrong pid). Do not `pkill -f` with patterns that match your own shell (killed my shell once).
- Amendment 3 (23:25): fallback moved to 04:45 and per-seed (not 'largest common row') because best.pt only keeps the best-so-far checkpoint, so seeds already cut at 20k could not be re-cut at a lower row; wall clock only.
- Part B cut to 20k episodes (amendment 2, 23:16) because measured ~1700 s/2000 eps made 30k finish ~05:40; cut decided on wall clock only, before any B result.
- Do not put helper scripts in /tmp: a stray /tmp/inspect.py shadows the stdlib. Use scripts/dev/.
- No Co-Authored-By trailer (task instruction). Push to origin refused (403): commits stay local.

## Time check
01:21 UTC, run 11 (check only): all 3 trainings, cutters, watchers and deadline_kill alive. Rows: s1 14000 (10255 s), s2 12000 (10256 s), s3 10000 (8866 s). Memory 2.5 GB available, load 3.1. Projections: s1 ~02:45-03:00, s2 ~03:15-03:30, s3 ~04:00-04:30. No action needed.
01:06 UTC, run 10 (check only): all 3 trainings, cutters, watchers and deadline_kill alive. Rows: s1 12000 (8861 s), s2 10000 (8961 s; last row 1695 s), s3 8000 (7673 s). Memory 2.5 GB available, load 3.0. Projections: s1 ~02:40-03:00, s2 ~03:15-03:30, s3 ~04:00-04:30. No action needed.
00:50 UTC, run 9 (check only): all 3 trainings, cutters, watchers and deadline_kill alive. Rows: s1 12000 (8861 s; last row 1245 s), s2 8000 (7266 s), s3 8000 (7673 s; last row 1191 s, faster). Memory 2.6 GB available, load 3.5. Projections: s1 ~02:40-03:00, s2 ~03:20-04:15, s3 ~03:15-04:30. No action needed.
00:37 UTC, run 8 (check only): all 3 trainings, cutters, watchers and deadline_kill alive. Rows: s1 10000 (7616 s; last row 1019 s), s2 8000 (7266 s), s3 6000 (6482 s; ~2200 s/row). Memory 2.6 GB available, load 3.1. Re-checked scripts/analyze_B.py against the preregistered rule and evaluate.py output keys: they match. Projections: s1 ~02:40-03:00, s2 ~03:05-03:30, s3 ~04:20-04:45. No action needed.
00:19 UTC, run 7 (check only): all 3 trainings, cutters, watchers and deadline_kill alive. Rows: s1 8000 (6596 s; ~1820 s/row), s2 6000 (5733 s), s3 4000 (4268 s). Memory 2.75 GB available, load 3.2. Projections unchanged: s1 ~03:05, s2 ~03:50, s3 ~04:30-04:45. No action needed.
00:04 UTC, run 6 (check only): all 3 trainings, cutters, watchers and deadline_kill alive. Rows: s1 6000 (4775 s), s2 6000 (5733 s; ~1500 s/row lately), s3 4000 (4268 s; ~2100 s/row). Memory ~2.5 GB available, load 3.1. Projections unchanged: s1 ~03:00, s2 ~03:50, s3 ~04:30-04:45. No action needed.
23:49 UTC, run 5 (check only): all 3 trainings, cutters, watchers and deadline_kill alive. Rows: s1 6000 (4775 s, ~1700 s/row), s2 4000 (4232 s; 2nd row took 2566 s), s3 2000 (2160 s; row 4000 not yet at 4124 s). Memory 3.0 GB available, load 3.0. Projections at current rates: s1 ~03:00, s2 ~04:00-04:20, s3 ~04:30-04:50 (may hit the 04:45 amendment-3 stop; that is preregistered). No action needed.
23:35 UTC, run 4 (check only): all 3 trainings, 3 cutters, 3 watchers and deadline_kill alive; rows: s1 4000 (3069 s), s2 2000 (1666 s), s3 2000 (2160 s). Memory 3.2 GB available. At s3's current 2160 s/row it reaches 20000 at ~04:40, just inside the 04:45 stop; amendment 3 covers it if not. No action needed.
23:30 UTC, run 3: all jobs healthy (h2_s1 row 4000, s2 row 2000, s3 row 2000). Wrote amendment 3 + deadline_kill, morning report draft. Nothing else to launch (3 heavy slots busy). Next iterations until ~03:05 are check-only; keep them short.
23:22 UTC, run 2. Stages 1-4 done; Part A done and in findings.md (plus exploratory breakdown). Part B training on schedule after the cut: training ends ~03:05-03:25, evals ~03:40-04:05, leaving ~2.5 h for write-up before 06:40. Remaining: B results + write-up, dqn_simple_s2 (secondary, optional), MORNING-REPORT.md, DONE.
