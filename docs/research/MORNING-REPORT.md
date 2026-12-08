# Morning report

Lev, this is what the overnight run did. Every number below comes from a committed results file; paths are given.

## What was built

- A rewritten 2-player Podkidnoy Durak engine in `src/engine/fast_game_state.py`, with the rules written out in `docs/rules.md` (pagat rules: bout cap at the defender's hand size when the bout started, throw-ins after a pick-up, draws allowed). It passed a 100,000-game fuzz test with an independent card-accounting oracle (`results/fuzz100k.txt`) and was compared with the legacy engine on `main` (`results/legacy_compare.json`). Random play runs at about 1237 games per second (`results/engine_speed.json`).
- The observation now includes public information that was missing: cards known to be in the opponent's hand, talon size and the face-up trump.
- Baseline agents (random, SimpleAgent from the CS229 report) and a seat-swapped evaluation harness with 95% confidence intervals (`src/evaluation/`).
- An exact endgame solver for the moment the talon runs out, when 2-player Durak becomes a perfect-information game (`src/engine/endgame.py`, numba version `src/engine/endgame_nb.py`, tested against the engine).

## Baselines

- Random against SimpleAgent scores 0.0169 [0.0144, 0.0193], close to the roughly 1% in the CS229 report (`results/baselines/`).
- The existing DQN, trained against SimpleAgent for 30,000 episodes, scores 0.222 [0.209, 0.235] (seed 0) and 0.225 [0.212, 0.238] (seed 1) against it (`results/dqn_baseline/`). Like the agents in the CS229 report, it does not clear the SimpleAgent bar.

## The gap

How decided is a game of 2-player Durak when the talon runs out, how much is exact endgame play worth against the standard lowest-card heuristic, and does a learned midgame add anything once both sides play the endgame exactly? The targeted search (`docs/research/search-log.md` S66-S80, Russian sources included) found exact endgame solvers on GitHub with no published statistics, a complexity result (Bonnet 2016) with no measurements on real deals, and MCTS work (Zarlykov 2023, larsenbier) that does not isolate the endgame. Details: `docs/research/literature-map.md`.

## Results

- Part A, preregistered, both thresholds met. Exact endgame play on top of SimpleAgent beats plain SimpleAgent 0.631 [0.625, 0.637] over 5000 seat-swapped deals (`results/main/A1_simple_eg_vs_simple.json`). In SimpleAgent self-play, the realised result differs from the perfect-play value at talon exhaustion in 20.6% [19.5, 21.7] of games (`results/main/A2_summary.json`). The player attacking at exhaustion has a forced win in 61.4% of solved positions. Real endgames are cheap to solve: median 688 nodes.
- Part B, preregistered, H2 rejected. A DQN trained only on the midgame (episodes end when the talon runs out, reward = solved value), with the exact solver playing the endgame for both sides, scores 0.235 [0.222, 0.249], 0.254 [0.240, 0.268] and 0.229 [0.215, 0.242] against SimpleAgent's midgame over 2000 seat-swapped deals per seed (`results/main/B_h2_s{1,2,3}.json`, `results/main/B_summary.json`). Every upper bound is below 0.5, which the preregistered rule counts as rejected. So the lowest-card midgame is hard to beat for this learner even when the endgame is taken out of the picture, and the endgame alone is worth a lot (A1). Together these say that this DQN loses before the talon runs out, not only in the endgame, and that a cheap exact endgame solver is the easiest gain available.

## How confident

Part A: high for this rule set and this heuristic. The intervals are tight, the design was preregistered before the runs, and solver budget overruns are counted and small. Part B: high that this learner (double DQN, small MLP, 20,000 episodes against one opponent) loses to the lowest-card midgame, since all three seeds sit far below 0.5 with tight intervals. Low as a statement about learned midgames in general: a stronger learner or self-play might do better. One more caveat: in Part B the solver hit its 2,000,000-node budget on thousands of moves (3,128 to 6,522 per side per 4000 games), so those endgames were partly played by each side's base policy. The total number of endgame moves was not logged, so I cannot give the share.

## Where things are

`docs/research/findings.md` (short paper), `docs/research/preregistration.md` (with dated amendments 1 to 4), `docs/research/STATE.md` (decisions and reasons), `results/` (all numbers), `results/figures/`.

## Unfinished

- The C++ port was out of scope.
- Part B training was cut from 30,000 to 20,000 episodes for time (amendment 2). All three seeds reached 20,000.
- The Part B final evaluations took 1.3 to 2.4 hours each, not the 35 minutes first estimated. Amendment 4 set a hard stop at 06:10 UTC, but all three finished (04:13, 04:25, 05:12 UTC), so it was not used. I stopped the hard-stop timer after the last evaluation.
- The third seed of the plain DQN baseline (dqn_simple_s2, secondary) was not run, because no process slot was free.
- The solver fallback share per move in Part B is unknown (only counts were logged).
- Pushing to origin was refused (403), so the commits are only local on the box, on branch research/durak-night.
