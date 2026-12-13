# Preregistration: second night of the learner comparison on 2-player Durak

Written 2026-12-12 between 18:50 and 19:10 UTC, before any new run. Code: branch `research/night2` (from `research/learners`), the commit that adds this file. Changes after the first run go into dated amendments at the end.

## Question

Lev asked for four follow-ups to `docs/research/learners/findings.md`:

1. **Larger budget.** Where do DMC and NFSP, which were still improving at 400,000 games, level off?
2. **Best-response evaluation.** How do the learners do against each other, and how exploitable is each frozen learner, measured by a freshly trained best response?
3. **Greedy evaluation.** How do the PPO policies score when played greedily instead of sampled?
4. **Move history.** What changes when the move history is added to the observation, as DouZero did?

No other learner or experiment is run. No outside code, bots or data are used; DouZero (Zha et al. 2021) is followed only for the idea of encoding the move history, not for code.

## What stays the same

Engine, rules, the 38 masked actions, the 2x256 MLP body, every learner's hyperparameters and the evaluation harness are those of `docs/research/learners/preregistration.md`. Evaluation is always seat-swapped: each deal is played twice with the seats swapped, a deal pair scores win 1, draw 0.5, loss 0 averaged over the two games, and the 95% confidence interval is the normal approximation over deal pairs. Final evaluations use 2,000 deals (seeds 0 to 1,999); learning curve points use 500 deals (seeds from 1,000,000). Seeds 1, 2, 3.

Checks done before this file (on the compute machine, `runs/ident`, `runs/loadcheck`, not committed): the test suite passes (36 tests, plus 5 new ones in `test/test_night2.py`); with the new code, 2,000-game PPO, DMC and NFSP runs without history give a learning log and final score identical to the old code; the frozen-policy loader reproduces the old final scores of the greedy learners (DMC, DQN) exactly. For the sampled learners it gives scores within 0.02 of the old ones (for example PPO seed 1: 0.705 against 0.709), because sampling on a different machine draws different moves after the first tiny numerical difference. Therefore every comparison between greedy and sampled play below uses evaluations run tonight on the same machine and the same deals, not last night's numbers.

Compute: a rented 64-core machine (AMD EPYC 7B12), one process per job, one thread each, at most 56 jobs at once (`scripts/night2_queue.py`). The GPU (RTX 5060, compute capability 12.0) is not supported by the installed torch 2.5.1, and the networks are small, so everything runs on the CPU. Measured speeds with 8 jobs running: DMC about 290 games per second, PPO about 170, NFSP about 80, PPO with history about 90, DMC with history about 180, best-response PPO about 230.

## 1. Larger budget

- **DMC: 4,000,000 games** (10 times last night's budget), seeds 1 to 3. About 4 hours each.
- **NFSP: 2,000,000 games** (5 times), seeds 1 to 3. About 7 hours each; NFSP is the slowest learner per game and 2 million is what fits before the analysis has to start.
- Hyperparameters exactly as last night. The ones that are defined relative to the budget scale with it: the checkpoint schedule (0.1%, 0.25%, 0.5%, 1%, 2%, 3%, then every 5%) and NFSP's exploration, which decays linearly from 0.06 to 0.001 over the whole budget. So NFSP explores for longer in absolute games than last night; this is part of "the same learner with a larger budget".
- Safety: each run stops after 9 hours of training even if unfinished, then does its final evaluation on the network it has. If that happens it is reported as an amendment with the number of games reached.
- **Metrics.** Final score against SimpleAgent (2,000 deals, `last.pt`); the learning curve against SimpleAgent (500 deals per point), compared with last night's curves on the same games axis; the curve point at 400,000 games (part of both schedules).
- **How it will be read.** Per seed, the gain over the last part of training is the mean of the last three curve points (90%, 95%, 100% of the budget) minus the mean of the three points at 60%, 65% and 70%. A learner has **levelled off** if that gain is below 0.02 on every seed, is **still improving** if it is above 0.02 on every seed, and is **mixed** otherwise. The final score is compared with last night's 400,000-game final score of the same learner and seed. For NFSP the preregistered output stays the average policy, sampled; as a secondary metric, the final NFSP checkpoint is also evaluated as average policy played greedily and as best-response network played greedily, on deals 0 to 1,999 (last night this was exploratory), and so are last night's three final NFSP networks, on the same deals (`scripts/nfsp_diagnostic.py`).

## 2. Best responses and cross-play

**Best response.** For each frozen target a fresh PPO network (random start, `src/training/best_response.py`) is trained for **400,000 games** against the target only. It uses PPO's hyperparameters unchanged; the best response sits in seat 0 in half of each batch's games and in seat 1 in the other half, and learns only from its own moves. Its learning curve is evaluated against the target (500 deals). Its final network is evaluated against the target on 2,000 deals, both sampled (as trained, **primary**) and greedy (secondary). One best-response seed per target; the seed of the best response is the target's seed.

Targets, each as evaluated last night unless said otherwise: the final networks of all 15 runs of last night (PPO, clone then PPO, DMC, DQN control, NFSP average policy sampled; 3 seeds each); the PPO and clone-then-PPO networks played greedily (6); SimpleAgent (3 best-response seeds, as a calibration: how much a best response trained this way gains against a fixed rule-based opponent); and, once they exist, the final networks of the new runs (DMC 4M, NFSP 2M, PPO with history sampled and greedy, DMC with history; 15).

**How it will be read.** The best response's final score against the target, s, is a lower bound on how much the target can be exploited (a perfect best response would score at least s). A target is **exploitable** if the CI lower bound of s is above 0.5. The learners are compared by their mean s over the three seeds; differences of a few hundredths are not ranked. A low s can also mean that 400,000 games of PPO were not enough to find the target's weaknesses; the best response's learning curve shows whether it was still rising.

**Cross-play.** Every final network plays every final network of a different learner or mode on 2,000 deals (`scripts/crossplay.py`): last night's 15 in their preregistered modes, the 6 greedy PPO variants, and the 15 new ones (above) once they exist; also every PPO network sampled and greedy against SimpleAgent. **How it will be read.** For a pair of learners, the 9 seed pairings are listed; "A beats B" if all 9 CI lower bounds are above 0.5, "B beats A" if all 9 upper bounds are below 0.5, otherwise not decided. Each entrant's mean score against all others gives an overall table; it depends on which entrants are in the pool and is read as a description, not a rating.

## 3. Greedy evaluation of PPO

The final networks of PPO, clone then PPO, and PPO with history are evaluated greedily (always the most likely legal move) and sampled, against SimpleAgent on deals 0 to 1,999, on the compute machine. **Read as** the paired difference greedy minus sampled per seed, with a 95% CI over the 2,000 deal pairs (same deals for both). "Greedy is better" for a learner if every seed's CI is above 0, "worse" if every seed's CI is below 0, otherwise not decided. Greedy and sampled also enter the cross-play and best-response pools, which shows whether greedy play is more exploitable.

## 4. Move history

- The observation is extended by the last **16 moves** of the game, most recent first (`src/training/runner.py`, `encode_history`). Each move is a one-hot over the 38 actions plus one value that is 1 if the observing player made the move; slots before the start of the game are zero. 16 x 39 = 624 extra inputs, 853 in total. Every move in Durak is public, so this adds no hidden information.
- Difference from DouZero: DouZero runs an LSTM over the last 15 moves; here the window is fed flat into the same 2x256 MLP, so that the network body stays the one all learners share and the only change is the input.
- **Runs:** PPO with history and DMC with history, **400,000 games**, seeds 1 to 3, all else identical to last night's PPO and DMC runs. Compared with last night's PPO and DMC runs (same code path; the check above showed that the new code reproduces the old training exactly when history is off).
- **Metrics:** as last night: final score against SimpleAgent with CI, learning curve, first checkpoint reaching 0.3, 0.4 and 0.5, mean score over the curve (AUC); plus the cross-play of history against no-history networks and the best-response score against each.
- **How it will be read.** For each learner: history **helps** if every history seed's final-score CI lower bound is above the mean of the three no-history seeds, **hurts** if every history seed's CI upper bound is below that mean, otherwise no clear difference. The head-to-head cross-play (9 seed pairings) is read with the rule in section 2.

## What is committed

`results/night2/`: for every run and best response its `train_log.csv`, `final_eval.json` and `config.json`; every cross-play result JSON; summary tables and figures (`results/night2/figures/`). The final checkpoint of each new run (`runs/<run>/last.pt`) is added with `git add -f`. Anything not listed above is exploratory and labelled so.

## Amendments

### Amendment 1 (2026-12-12 18:52 UTC)

Clerical only: the header says the file was written between 18:50 and 19:10 UTC. It was written between about 18:40 and 18:47 UTC and committed at 18:47:34 UTC (commit 59d15d5); the job queue started the first new runs at 18:47:39 UTC by the compute machine's clock, which agreed with this box's clock to within a few seconds when checked. The test runs before that (`runs/bench`, `runs/ident`, `runs/loadcheck`) were throughput and correctness checks only and are not used as results. Nothing else changes.

### Amendment 2 (2026-12-12 19:12 UTC)

Added after seeing interim best-response learning curves, when 4 of the 24 first best responses had finished (their final scores were not looked at); the 2M-game jobs started at 19:12 UTC, a few seconds before this text was committed: the best response against PPO seed 1 scored 0.23 against its target at 200,000 games and 0.40 at 360,000 games, so it was still rising fast and 400,000 games will understate how exploitable the stronger learners are. Since most cores of the compute machine are free once the first best responses end, a second set of best responses is added with the same code and settings but a budget of **2,000,000 games** (folders `runs/br2m_<target>`), against: last night's 15 final networks, the 6 greedy PPO variants, SimpleAgent (3 seeds), and the final networks of the history runs (PPO sampled and greedy, DMC) and of DMC 4M. Not against NFSP 2M, which finishes too late for a 2M-game best response before the deadline; NFSP 2M gets only the 400,000-game best response. The 400,000-game best responses stay the preregistered result and are reported in full; the 2M-game ones are read with the same rules (exploitable if the CI lower bound is above 0.5) and reported next to them. If a 2M-game best response cannot finish before about 05:30 UTC it is stopped, and its last curve point is reported as such, labelled unfinished.

### Amendment 3 (2026-12-12 19:45 UTC)

The NFSP 2M runs are slower than measured before the start: about 48 games per second between 60,000 and 100,000 games with about 40 jobs on the machine, against about 80 with 8 jobs. At that speed they reach about 1.5 million games when the preregistered 9-hour cap stops them (about 03:50 UTC), not 2 million. They are not restarted with a smaller budget, because that would throw away the hour already run and finish no earlier. If a run is stopped by the cap, it is reported with the number of games it reached; its final evaluation is the network at that point, as the cap already provides; its exploration rate will then not have reached its final value, which is reported. The gain is then computed with the same spacing on the curve that exists: the mean of its last three curve points minus the mean of the three curve points 30% of the 2M budget (600,000 games) earlier. The verdict rule (below 0.02 on every seed: levelled off; above 0.02 on every seed: still improving; otherwise mixed) is unchanged. Written before any NFSP 2M curve point beyond 100,000 games existed.

### Amendment 4 (2026-12-12 22:55 UTC)

From about 22:10 UTC the compute machine refuses the development box's SSH key (`Permission denied (publickey)`; the host key is unchanged, so it is the same machine, and the jobs on it may still be running). The last copy-back that succeeded was at 22:08. The development box has no vast.ai credentials, so access cannot be restored from here. If access comes back, nothing changes. If it has not come back by the time the findings must be written (06:30 UTC at the latest), the results are read from what was copied back by then: runs with a `final_eval.json` are reported as planned; a run without one is reported as unfinished, with the number of games it reached and its last curve point (500 deals), as amendment 2 already says for the 2M-game best responses. DMC 4M and NFSP 2M runs without a final evaluation get the gain of amendment 3 (mean of the last three curve points minus the mean of the three points 30% of their budget earlier), labelled as a run stopped early. Jobs that had not started by 22:08 (best responses and cross-play for the DMC 4M and NFSP 2M finals) are reported as not run. The machine cannot then be destroyed from the development box; it stops itself at 08:30 UTC, and the report will say so. Written when the last copied curve points of these runs were already visible (DMC 4M at 3,000,000 games, NFSP 2M at 500,000), so this reading is not blind to them.

### Amendment 5 (2026-12-12 22:50 UTC, clerical)

Access to the compute machine had not returned by run 4, so amendment 4 applies. Applying the amendment-3 gain to the NFSP 2M runs, which stopped at 500,032 games (25% of the budget), puts all three comparison points (30% of the budget, 600,000 games, before each of the last three points) before game 0; the computation then falls back to the curve point at 0 games, the untrained network, and the result (+0.17 to +0.23) would measure the whole of the first 500,000 games of learning, not whether the run had levelled off. The gain is therefore reported as not computable for any run whose third-last curve point is earlier than 30% of its budget, and the NFSP 2M reading is "not computable". This only affects NFSP 2M; the DMC 4M gain (3,000,000 games) is computed as amendment 4 says. Written after seeing the NFSP numbers, so it is labelled as a correction of a computation that does not mean what amendment 3 meant, not as a blind rule. In the 2,000,000-game best-response table, unfinished runs are now listed with their games reached and last curve point (500 deals), as amendments 2 and 4 already say.

### Amendment 6 (2026-12-13 10:50 UTC): the full results were recovered after the write-up

The findings and the morning report were first written at about 22:50 UTC on 12 Dec from the data copied back by 22:08, under amendments 4 and 5, and the night was closed at 06:15 UTC on 13 Dec without access. The compute machine had in fact kept running. Its queue finished all 705 jobs with none failed at 04:26 UTC on 13 Dec (`results/night2/queue_log.txt`, `queue_status.txt`). Lev copied `/root/durak/runs/` off the machine from his laptop on 13 Dec, the copy was merged into `runs/` on the development box at about 10:40 UTC, and the machine has been destroyed. This amendment is written after the full results were seen. It changes no rule; it only says which of the earlier rules now apply.

- Every run the plan lists now has its final evaluation, so the fallback reading of amendment 4 (runs without a final evaluation reported as stopped early) and the correction of amendment 5 (NFSP gain not computable) are no longer used. The findings and the report are rewritten from the full results, and the analysis is rerun without the `--stopped` flag.
- The three DMC 4M runs reached their 4,000,000 games and are read as section 1 says.
- The three NFSP 2M runs were stopped by the preregistered 9-hour cap, as amendment 3 expected, at 1,678,656, 1,709,056 and 1,671,104 games, and were evaluated on the networks they had then. Their gain is computed as amendment 3 says. Everything that the plan says about "the NFSP 2M final networks" (best responses, cross-play, components) was run on these capped networks.
- All 36 best responses of 2,000,000 games finished (the last at 02:36 UTC), before the 05:30 limit of amendment 2, so none is reported as unfinished.
- Clerical: the per-run files under `results/night2/runs/` had never been committed, because the `runs/` line of `.gitignore` also matches that folder, although the earlier findings cited them as committed. They are now added with `git add -f`.
