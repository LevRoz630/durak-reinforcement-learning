# Hypotheses

Status values: open, supported, rejected, covered by literature, dropped.
Search-log entries are referred to as S<n> (`docs/research/search-log.md`).
Compute estimates assume one CPU core per process, 3 processes at once.

## H1. Much of 2-player Durak is decided by the endgame, and exact endgame play alone beats the standard heuristic

- **Claim.** Once the talon is exhausted, 2-player Durak is a perfect-information game (each player can deduce the other's hand). (a) Exact endgame play added to SimpleAgent (lowest card first, the CS229 baseline) beats plain SimpleAgent; (b) under SimpleAgent play, a measurable share of games change outcome after talon exhaustion relative to the perfect-play value at that moment.
- **Nearest work.** CS229 report (S0): depth-4 minimax with a learned evaluation in the endgame, did not beat SimpleAgent; SimpleHandicapped (random endgame) wins 15% vs SimpleAgent, so the endgame matters, but no exact solving and no measure of how decided positions are. Bonnet 2016 (S19, S25, S26): computational complexity of perfect-information Durak (theory, no measurement on real 36-card deals). Repos mildbyte/durak and ami12111/durak (S30, S32) implement endgame minimax / alpha-beta, but report no statistics on outcome determination or on how much endgame play is worth. Zarlykov 2023 thesis (S22): ISMCTS/MCTS agents, tournament tables, no exact endgame analysis (to be confirmed by the targeted search).
- **Experiment.** (a) simple+eg vs simple, seat-swapped, N deals. (b) For simple vs simple games, solve the position at talon exhaustion, compare with the realised result.
- **Compute.** Minutes (pilot) to ~1 h (large N).
- **Outcomes.** (a) score > 0.5 with CI above 0.5 means exact endgame play is worth a measurable amount against the heuristic. (b) the fraction of games whose outcome differs from the perfect-play value measures how much the heuristic "throws away" in the endgame.
- **Targeted search.** S66-S80, literature-map section "Targeted search: endgame determination (H1/H2)": (b) fraction decided at exhaustion: gap confirmed; gain from exact endgame play: partly covered (CS229 handicapped agent; larsenbier MCTS, 100 games, transfer variant).
- **Pilot.** (a) 500 deals: score 0.644 [0.624, 0.663] (`results/pilots/simple_eg_vs_simple_500.json`). (b) 2000 deals: realised result equals perfect-play value in 77.4% [75.6, 79.3] (`results/pilots/endgame_values_simple_simple_2000.json`).
- **Main results.** A1 (5000 deals, 10,000 games): simple+eg vs simple 0.631 [0.625, 0.637]. A2 (5000 deals): realised result differs from perfect-play value at exhaustion in 20.6% [19.5, 21.7] of solved games.
- **Status.** supported (both preregistered thresholds met).

Stage 2 note: full-game DQN seed 0 scores 0.222 [0.209, 0.235] vs SimpleAgent (`results/dqn_baseline/dqn_simple_s0_best_vs_simple.json`); it does not clear the bar.

## H2. A learned midgame policy beats the lowest-card heuristic when both sides play the endgame perfectly

- **Claim.** With the endgame handled exactly for both players, a DQN agent trained on the midgame only (episode ends at talon exhaustion with reward = solved value) scores above 0.5 against SimpleAgent+endgame solver.
- **Why it matters.** It separates where the skill in Durak lies: if the heuristic midgame is hard to beat, most of the learnable edge is in the endgame (which is solvable); if it can be beaten, the midgame contains strategy (card retention, trump conservation, deliberate pick-ups) that the heuristic misses.
- **Nearest work.** CS229 report: learned agents never beat SimpleAgent (but tiny feature sets, 500 games). Ebert 2017 thesis (S35): DDPG for Durak. Zarlykov 2023 (S22). Semion4ik/durak-ai-case-study (S32, PyTorch agent, source not public). None isolates the midgame by fixing exact endgame play.
- **Experiment.** 3 training seeds of DQN (midgame only, `--endgame solver`, opponent simple+eg), evaluated as dqn+eg vs simple+eg with the seat-swapped harness on held-out deals.
- **Compute.** ~1.5-3 h per seed (numba solver).
- **Outcomes.** Score CI above 0.5 for all seeds: supported. CI below 0.5: rejected for this learner (the heuristic midgame is strong). Mixed: inconclusive.
- **Targeted search.** sub-question (c), gap confirmed (S66-S80).
- **Status history.** preregistered as Part B (amendment 1); trained 22:22-02:53 UTC, cut at 20,000 episodes (amendment 2); final evals finished 04:13-05:12 UTC.
- **Main result.** 3 seeds, 2000 seat-swapped deals each, dqn+egfast vs simple+egfast: 0.235 [0.222, 0.249], 0.254 [0.240, 0.268], 0.229 [0.215, 0.242] (`results/main/B_h2_s*.json`, `results/main/B_summary.json`).
- **Status.** rejected (for this learner and budget: double DQN, 20,000 episodes; every seed's CI upper bound < 0.5).

## H3. First-attacker advantage under pagat rules

- **Claim.** The player holding the lowest trump (who attacks first) wins more than half of the decided games between equal agents.
- **Nearest work.** veniamin-ilmer/durak-analysis (S30, heuristic win rates) may report this; not yet checked.
- **Pilot.** simple vs simple: first attacker wins 0.511 of 5000 games; random vs random: 0.492. Small effect.
- **Status.** dropped: small effect in pilot, and veniamin-ilmer/durak-analysis (S30) and Zarlykov (S22) already report first-player effects near +1% / not significant.

## H4. Value of public information (known picked-up cards) for a learned agent

- **Claim.** Removing the opponent-known-cards block from the observation lowers a DQN agent's score.
- **Nearest work.** renata-ramil/durak-ai (S32): expectiminimax with a belief tracker; README reports 84% vs random with card memory vs 62% without (100 games). Covers the general point for a search agent, not for RL.
- **Status.** dropped for tonight: partly covered (S32), and the full-game DQN does not yet beat SimpleAgent (0.222), so an ablation would compare two weak agents.
