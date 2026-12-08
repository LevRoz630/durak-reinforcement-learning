# Preregistration

Committed 7 Dec 2026, before the main runs below start. Part A is fixed by this commit. Part B (learned midgame, H2) will be added as a dated amendment before its runs start; adding Part B does not change Part A.

Code version: the commit that adds this file. Rules: `docs/rules.md`. Solver: `src/engine/endgame.py`.

## Part A: how decided is 2-player Durak when the talon runs out? (H1)

### Question

When the talon is exhausted, 2-player Podkidnoy Durak becomes a perfect-information game. (A1) How much does exact endgame play gain over the lowest-card heuristic (SimpleAgent, CS229 report)? (A2) In games between two SimpleAgents, how often does the realised result differ from the game-theoretic value of the position at the moment the talon runs out, and how is that value distributed?

Search evidence that this is open: `docs/research/literature-map.md`, section "Targeted search: endgame determination (H1/H2)", search-log entries S66-S80. Nearest works: CS229 report (random endgame vs SimpleAgent ~15%; depth-4 minimax with learned evaluation did not beat SimpleAgent; no exact solving), Bonnet 2016 (worst-case complexity only), Zarlykov 2023 thesis (no endgame-only experiment), larsenbier/Durak-Endgame-MCTS (sampled MCTS late in the talon, 100 games, transfer variant), mildbyte/durak, ami12111/durak, gerdaroot/durak-solver (exact endgame solvers, no statistics).

### A1 design

- Agents: `simple+eg` (SimpleAgent until the talon is empty, then an optimal move from the exact solver, ties broken by SimpleAgent's own choice; solver budget 200,000 nodes per move, on budget overrun it plays SimpleAgent's move and the fallback is counted) vs `simple`.
- Deals: seeds 100000-104999 (5000 deals, disjoint from the pilot's 0-499), each played twice with seats swapped (10,000 games).
- Command: `python -m evaluation.evaluate simple+eg simple 5000 100000 results/main/A1_simple_eg_vs_simple.json`
- Metric: score of simple+eg (win 1, draw 0.5, loss 0), 95% CI over the 5000 per-deal pair means (normal approximation).
- Threshold: H1a is supported if the CI lower bound is above 0.5, rejected if the CI upper bound is at or below 0.5, otherwise inconclusive. The effect size (score - 0.5) is reported in all cases.

### A2 design

- Games: SimpleAgent vs SimpleAgent (deterministic, so one game per deal), seeds 100000-104999.
- At the first moment the talon is empty, the position is solved exactly (budget 3,000,000 nodes; positions over budget are excluded and their count reported).
- Command: `python scripts/pilot_endgame_values.py simple simple 5000 results/main/A2_values.csv 100000`, summarised with `python scripts/analyze_endgame_values.py results/main/A2_values.csv results/main/A2_summary.json`.
- Metrics: (i) fraction of solved games whose realised result differs from the perfect-play value ("flip rate"), with a 95% normal CI; (ii) the distribution of perfect-play values (win/draw/loss) for the player attacking at exhaustion; (iii) solver cost (median, 95th percentile, max nodes; number over budget).
- Threshold: H1b ("a measurable share of games change outcome after talon exhaustion under heuristic play") is supported if the flip-rate CI lower bound is above 0.05.
- Pilot values (seeds 0-1999, `results/pilots/endgame_values_simple_simple_2000.json`) are reported separately and are not pooled with the main run.

### Analysis notes

- No other comparisons from Part A will be presented as confirmatory. Anything else (for example by hand size at exhaustion) is exploratory and labelled so.
- If the solver budget is exceeded in more than 5% of A2 positions, the result is reported with that caveat and with bounds assuming all excluded games flipped / did not flip.

## Amendment 1 (7 Dec 2026, ~22:25 UTC): Part B added before any Part B run starts

This adds Part B. Part A above is unchanged.

## Part B: does a learned midgame beat the lowest-card midgame when both sides play the endgame exactly? (H2)

### Question

With exact endgame play fixed for both players, does a DQN policy trained only on the part of the game before the talon runs out score above 0.5 against SimpleAgent's midgame? Search evidence: literature-map section "Targeted search: endgame determination (H1/H2)", sub-question (c), gap confirmed (S66-S80).

### Training (3 independent seeds: 1, 2, 3)

- Command: `python -m training.train --opponent simple+eg --endgame solver --eg-node-limit 200000 --episodes 30000 --seed <s> --eval-every 2000 --eval-deals 200 --out runs/h2_s<s>`
- Episode ends when the talon is exhausted; reward = exact value of that position for the agent (+1/0/-1) from the numba solver (`src/engine/endgame_nb.py`). If the solver exceeds 200,000 nodes, the game is played out by SimpleAgent on both sides and the realised result is the reward; the count is reported (`summary.json`, eg_timeouts). Reason: pilots (`results/pilots/smoke_h2*`) showed that with exploration many exhaustion positions have very large hands; a 2M budget still overran in 17% of episodes and made training too slow for the night.
- All other hyperparameters as in `src/training/train.py` defaults (see STATE.md decisions). No tuning on the evaluation deals.
- Checkpoint used for the final evaluation: `best.pt` (highest in-training score vs simple+eg on deals with seeds >= 10^6, disjoint from the final evaluation deals).

### Final evaluation

- `python -m evaluation.evaluate dqn:runs/h2_s<s>/best.pt+egfast simple+egfast 2000 100000 results/main/B_h2_s<s>.json`
- Both agents use the numba solver with a 2,000,000-node budget per move once the talon is empty (overruns fall back to the base policy's move and are counted).
- 2000 deals (seeds 100000-101999), each played with seats swapped (4000 games). Metric: score, 95% CI over pair means.

### Decision rule

- Supported: all three seeds have CI lower bound > 0.5.
- Rejected (for this learner and budget): all three seeds have CI upper bound < 0.5.
- Otherwise: mixed / inconclusive. The mean of the three seed scores is reported with all individual CIs.

### Secondary (exploratory, labelled as such)

- Full-game DQN baseline (no solver; seeds 0, 1, 2 trained vs simple) evaluated vs simple: does a plain learned agent clear the SimpleAgent bar? Reported with the same harness on deals 0-1999.

## Amendment 2 (7 Dec 2026, 23:16 UTC): training length cut to 20,000 episodes for all three seeds

Why: measured speed with three runs in parallel is about 1,700 s per 2,000 episodes (h2_s1 rows at 1374 s and 3069 s; h2_s2 first row at 1666 s). 30,000 episodes would end around 05:30-05:45 UTC for the later seeds, leaving no time for the final evaluation and write-up before the 06:40 UTC deadline. The decision uses only wall-clock time, not any score; no final evaluation of Part B has been run.

Change: each of seeds 1, 2, 3 is stopped right after it writes its 20,000-episode evaluation row (`scripts/cut_h2.sh` [path note: removed after the run, see git commit b37fa36]). The runs were launched with `--episodes 30000`, so the exploration schedule (epsilon from 1.0 to 0.05 over the first 40% of 30,000 = 12,000 episodes) is unchanged and is completed before the cut. `best.pt` is then the best in-training checkpoint among episodes 2,000-20,000. Nothing else changes: same final evaluation command, deals, metric and decision rule. If a seed fails to reach 20,000 episodes by 04:15 UTC, all seeds are cut at the largest episode row that every seed has reached, and that is recorded here as a further amendment.

## Amendment 3 (7 Dec 2026, 23:25 UTC): fallback deadline for seed 3

Why: seed 3 started 17 minutes after seed 1 and its first row took 2,160 s, so it is projected to reach its 20,000-episode row at about 04:15 UTC, exactly the amendment-2 fallback time. The amendment-2 fallback ("cut all seeds at the largest common row") cannot be applied cleanly once seeds 1 and 2 have already been cut at 20,000, because `best.pt` keeps only the best checkpoint so far. The decision uses only wall-clock time; no Part B final evaluation has been run and no in-training score was used.

Change: the fallback in amendment 2 is replaced by this rule. Any seed that has not written its 20,000-episode row by 04:45 UTC is stopped then (`scripts/deadline_kill.sh` [path note: removed after the run, see git commit b37fa36], started now) and evaluated with its `best.pt` (best in-training checkpoint among the rows it reached) using the unchanged final evaluation command. The number of episodes each seed reached is reported next to its result. A final evaluation takes about 35 minutes, so this still leaves time for the write-up before 06:40 UTC. Seeds that reach 20,000 episodes are unaffected. Deals, metric and decision rule are unchanged.

## Amendment 4 (8 Dec 2026, 03:29 UTC): hard stop for the final evaluations

Why: all three seeds reached their 20,000-episode row and were cut (02:24, 02:49, 02:53 UTC), and their final evaluations started at 02:25, 02:49 and 02:54 UTC. The 35-minute estimate in amendment 3 was based on a 20-deal timing test and was wrong: a second 20-deal timing probe run at about 03:27 under the current load took 140 s, which puts each 2,000-deal evaluation at about 3 hours (projected finish about 05:25, 05:50 and 05:55 UTC). The evaluation script writes its result only at the end. The probe's score was not looked at for any decision and is not used anywhere. No Part B final result exists at the time of writing.

Change: the evaluations keep running unchanged (same command, deals, metric and decision rule). Any evaluation still running at 06:10 UTC is stopped and that seed is reported as "not evaluated", with the reason. The preregistered decision rule needs all 3 seeds. If fewer than 3 finish, the per-seed results that exist are reported with their CIs, and the write-up states that the preregistered verdict could not be reached.
