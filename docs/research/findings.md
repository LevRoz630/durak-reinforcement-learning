# Findings (DRAFT, in progress; numbers below come only from committed results files)

## Question

When the talon runs out, 2-player Podkidnoy Durak becomes a perfect-information game. How decided is the game at that moment, how much is exact endgame play worth against the standard lowest-card heuristic, and does a learned midgame policy add anything once both sides play the endgame exactly?

## Why it is open

See `docs/research/literature-map.md` (section "Targeted search: endgame determination (H1/H2)") and `docs/research/search-log.md` S66-S80. Nearest works and what they leave open:
- Nguyen and Tovmasyan, CS229 report: an agent that plays the endgame randomly wins ~15% against SimpleAgent; depth-4 minimax with a learned evaluation did not beat SimpleAgent. No exact solving, no measure of how decided positions are.
- Bonnet, IJCAI 2016: perfect-information Durak is PSPACE-complete in the worst case. No measurements on real 36-card deals.
- Zarlykov, Charles University thesis 2023: determinised MCTS beats the lowest-card agent 76-85%. No endgame-only experiment.
- larsenbier/Durak-Endgame-MCTS (GitHub): sampled MCTS late in the talon beats a heuristic 85-90% over 100 games, transfer variant, no CIs.
- mildbyte/durak, ami12111/durak, gerdaroot/durak-solver: exact endgame solvers, no published statistics.

## Method

- Engine: `src/engine/fast_game_state.py`, rules `docs/rules.md` (pagat Podkidnoy, 2 players, draws allowed). Fuzzed over 100,000 random games (`results/fuzz100k.txt`).
- Exact endgame solver: memoised minimax over {win, draw, loss} (`src/engine/endgame.py`; numba version `src/engine/endgame_nb.py`), checked against the engine move by move (`test/test_endgame.py`).
- Harness: every deal played twice with seats swapped; score = win 1, draw 0.5; 95% CI over per-deal pair means (`src/evaluation/evaluate.py`).
- Preregistration: `docs/research/preregistration.md` (Part A before A1/A2; Part B added by dated amendment before its runs).

## Results

### Part A (preregistered, complete)

- **A1: exact endgame play is worth a lot against the heuristic.** SimpleAgent with exact endgame play (simple+eg) against plain SimpleAgent, 5000 deals with seats swapped (10,000 games, seeds 100000-104999): score 0.631, 95% CI [0.625, 0.637]; wins 61.8%, draws 2.6%, losses 35.6% (`results/main/A1_simple_eg_vs_simple.json`). The solver exceeded its 200,000-node budget on 1163 moves in total, where the agent fell back to SimpleAgent's move, so the true value of exact play is if anything slightly larger. Preregistered threshold (CI lower bound > 0.5): met.
- **A2: a fifth of heuristic games change outcome after the talon runs out.** In 5000 SimpleAgent-vs-SimpleAgent games (seeds 100000-104999), 4987 reached an empty talon; 4870 of those positions were solved exactly (117, 2.3%, over the 3M-node budget). The realised result matched the perfect-play value in 79.4% [78.3, 80.5], so it differed in 20.6% [19.5, 21.7] (`results/main/A2_summary.json`). The differences went both ways about equally (487 better for player 0 than the value, 517 worse). Preregistered threshold (flip-rate CI lower bound > 0.05): met.
- **Who is ahead at exhaustion.** Of the solved positions, the player attacking when the talon runs out has a forced win in 2991 (61.4%), a forced draw in 131 (2.7%) and a forced loss in 1748 (35.9%).
- **Solver cost.** Median 688 nodes, 95th percentile 109,239, maximum 2,943,288: real 36-card endgames are cheap to solve despite the worst-case PSPACE-completeness (Bonnet 2016).

Figures: `results/figures/scores.png`, `results/figures/A2_value_vs_result.png`.

### Part A, exploratory breakdown (not preregistered)

From the same A2 positions (`results/main/A2_exploratory.json`, figure `results/figures/A2_by_cards.png`; 95% Wilson CIs):
- The flip rate grows with the number of cards left in the two hands: 14.8% [11.6, 18.6] with 8 or fewer cards, about 21% with 9 to 14, 23.3% [20.0, 27.0] with 15 or more. Small endgames are more often played correctly by the heuristic, but even they are not.
- The hand-size difference at exhaustion is always even in these games. The attacker has a forced win in 65.6% [63.5, 67.5] of positions with equal hands, and in 67.9% [64.9, 70.8] when the attacker holds 3 or more cards fewer, but only 34.0% [28.9, 39.4] when holding 2 more cards than the defender.

### Part B (preregistered, running)
- B (learned midgame with exact endgame, 3 seeds): `results/main/B_h2_s{1,2,3}.json` (pending; the final evaluations started 02:25, 02:49 and 02:54 UTC and take about 3 hours each, see preregistration amendment 4).
- Training (all three seeds reached and were cut at 20,000 episodes per amendment 2; logs `results/main/h2_s{1,2,3}_train_log.csv`, figure `results/figures/training_curves.png`). The in-training evaluation (200 deals against simple+eg with the 200k-node Python solver, so not the final metric) stayed between about 0.15 and 0.26 for all three seeds. Best rows, which are the checkpoints saved as best.pt and evaluated: seed 1 0.250 [0.209, 0.291] at 14,000 episodes, seed 2 0.259 [0.214, 0.304] at 18,000, seed 3 0.254 [0.211, 0.297] at 16,000. The figure also shows the full-game DQN baselines without solver (dqn_simple_s0/s1), but those curves are scored against plain simple, not simple+eg, so the two sets of curves are not directly comparable; the like-for-like comparison is the final evaluation. Selecting best.pt by the maximum of noisy 200-deal estimates biases those in-training numbers upward; the final 2,000-deal evaluation on fresh deals does not have this bias.

### Secondary (exploratory)

- Full-game DQN (no solver) against SimpleAgent, 2000 deals: seed 0 0.222 [0.209, 0.235], seed 1 0.225 [0.212, 0.238] (`results/dqn_baseline/`); seed 2 was not run (no free process slot before the deadline). Like the CS229 agents, it does not reach SimpleAgent.

## Limitations

- One rule set (pagat Podkidnoy, one card at a time, no transfer, no trump-6 exchange).
- SimpleAgent is the only heuristic opponent.
- Solver budgets: positions over budget fall back to the heuristic (counted in the results files).
- Exact endgame values assume the endgame is played with full information, which holds in 2-player Durak once the talon is empty (every unseen card is in the opponent's hand). They do not apply to games with more players.
- Part B uses one learner (double DQN, small MLP, 20,000 training episodes per seed after preregistration amendment 2 cut the planned 30,000 for time) and one training opponent. A negative result there is about this learner and budget, not about learned midgames in general.
- The breakdown by hand size is exploratory: it was not preregistered and the buckets were chosen after seeing the A2 totals.

## Next steps

- Repeat A1/A2 with stronger heuristic opponents (for example determinised MCTS as in Zarlykov 2023) to see whether a fifth of games still flip after exhaustion.
- Measure how decided the game is earlier than exhaustion (for example with 1 to 6 cards left in the talon) using determinised solving.
- Extend to the transfer (perevodnoy) variant and to 3 or more players, where the endgame is no longer perfect-information.
