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

TODO(next run): fill from results/main/*.json and figures from `python scripts/make_figures.py`.

- A1 (exact endgame play vs heuristic): `results/main/A1_simple_eg_vs_simple.json`.
- A2 (how decided at talon exhaustion): `results/main/A2_summary.json`.
- B (learned midgame with exact endgame, 3 seeds): `results/main/B_h2_s{1,2,3}.json`.
- Secondary: full-game DQN vs SimpleAgent: `results/dqn_baseline/`.

## Limitations

- One rule set (pagat Podkidnoy, one card at a time, no transfer, no trump-6 exchange).
- SimpleAgent is the only heuristic opponent.
- Solver budgets: positions over budget fall back to the heuristic (counted in the results files).

## Next steps

TODO.
