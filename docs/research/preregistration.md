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
