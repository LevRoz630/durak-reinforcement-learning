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
- `docs/research/hypotheses.md` H1-H4 (needs status update after A1/A2).
- `docs/research/preregistration.md` Part A committed before A1/A2 started (21:56 UTC).

## Running jobs
- h2_s1: `python -m training.train --opponent simple+eg --endgame solver --eg-node-limit 200000 --episodes 30000 --seed 1 --eval-every 2000 --eval-deals 200 --out runs/h2_s1`, started 22:22 UTC, pid in runs/h2_s1/pid.
- h2_s2: same with --seed 2 --out runs/h2_s2, started 22:25 UTC.
- h2_s3: same with --seed 3 --out runs/h2_s3, started 22:39 UTC.
- Progress is only visible via train_log.csv rows (one per 2000 episodes). py-spy cannot attach (ptrace denied).
- CUT APPLIED 23:16 (amendment 2): cutters cut_h2_s1..s3 (scripts/cut_h2.sh, runs/cut_h2_s*/log) kill each training run right after its 20000-episode row. Measured ~1700 s per 2000 eps => projected cut times: s1 ~03:05, s2 ~03:15, s3 ~03:25 UTC; then watchers run final evals automatically. If any seed has not reached 20000 by 04:15, cut all at the largest common row (amendment 3).
- Speed (superseded): h2_s1 row 1 (2000 eps incl. 200-deal eval) at 1374 s => 30k eps ~5.7 h => s1 ~04:05, s2 ~04:10, s3 ~04:25 UTC if rate holds.
- Watchers after_h2_s1..s3 (scripts/after_h2.sh, pids in runs/after_h2_s*/pid) wait for each training pid to exit, copy train_log/summary to results/main, then run the preregistered final eval -> results/main/B_h2_s<s>.json (log runs/after_h2_s<s>/log). Tested the eval command on 1 deal: works.
- Finished: A1, A2, dqn_simple_s0/s1, fuzz, pilots (results committed).

## Next action
1. Check A2, dqn_simple_s1, h2_s1, h2_s2 (pids in runs/*/pid; `ps -p`).
2. Part A complete. Write its results into findings.md (run `python scripts/make_figures.py`, commit figures).
3. All 3 slots are used by h2_s1..s3. Keep at most 3 heavy processes. dqn_simple_s2 (secondary) only when a slot frees.
4. dqn_simple_s1 DONE: 0.225 [0.212, 0.238] vs simple (results/dqn_baseline/dqn_simple_s1_*). Still to do: seed 2 (`scripts/launch.sh dqn_simple_s2 python -m training.train --opponent simple --episodes 30000 --seed 2 --eval-every 2000 --out runs/dqn_simple_s2`, ~30 min) after h2_s3 is launched, then eval like seed 1.
5. When each h2 run finishes: the preregistered final eval `python -m evaluation.evaluate dqn:runs/h2_s<s>/best.pt+egfast simple+egfast 2000 100000 results/main/B_h2_s<s>.json`. Copy train_log.csv and summary.json to results/main/h2_s<s>_*.
6. Start writing docs/research/findings.md once A1/A2 are in (question, why open with S66-S80, method, results, figures via matplotlib into results/figures/, limitations). Update hypotheses.md statuses.
7. (DONE, amendment 2 at 23:16) CUT RULE (decided 22:46): at ~02:30-03:00 UTC, project finish from train_log rows. If any seed projects later than 04:40 UTC, write a dated amendment and kill ALL seeds right after each has written the SAME episode row (e.g. 20000); the watchers then evaluate best.pt. Never per-seed cuts. Original note: if H2 training is too slow to finish all 3 seeds by ~05:00, cut episodes for ALL seeds equally via a dated amendment, never selectively.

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
- Do not put helper scripts in /tmp: a stray /tmp/inspect.py shadows the stdlib. Use scripts/dev/.
- No Co-Authored-By trailer (task instruction). Push to origin refused (403): commits stay local.

## Time check
22:41 UTC (box clock), end of run 1. Stages 1-3 done; Part A (H1) done and written into findings.md; Part B (H2) 3 seeds training since 22:22-22:39 (target to start main runs was 03:30: met). Remaining: B final evals, dqn_simple_s2 (secondary), findings.md completion, MORNING-REPORT.md, DONE.
