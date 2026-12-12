# Findings, night 2: larger budgets, best responses, greedy play and move history

DRAFT, written in run 1 before results. Sections marked RESULTS PENDING are to be filled in from `results/night2/summary.md` once the runs finish. No number may be added here that is not in a committed file under `results/night2/` (or `results/learners/` for last night's runs).

## What was asked and what was run

Last night five learners (PPO, clone SimpleAgent then PPO, DMC, the DQN control and NFSP) trained on 2-player Durak for 400,000 games each, three seeds each, and were scored against the lowest-card SimpleAgent (`docs/research/learners/findings.md`). Lev asked for four follow-ups, and tonight's plan for them was written down before any run (`docs/research/night2/preregistration.md`):

1. A much larger budget for the two learners that were still improving: DMC for 4,000,000 games (ten times as many) and NFSP for 2,000,000 (five times; NFSP is the slowest learner per game and that is what fitted in the night), three seeds each, with last night's settings unchanged.
2. Best responses and cross-play. For each frozen final network, a fresh PPO network was trained for 400,000 games against it alone and then scored against it; its score is a lower bound on how much that network can be exploited. All final networks also played each other.
3. The PPO networks played greedily (always the most likely move) as well as sampled.
4. Move history in the observation: the last 16 moves of the game, added to the 229 numbers each learner already saw, for PPO and DMC at last night's 400,000-game budget.

Nothing else was run, and no outside code, bots or data were used. DouZero was followed only for the idea of giving the network the move history.

## How it was run

All training and evaluation ran on a rented 64-core machine, one process per job, one thread each, at most 56 at a time. The GPU in that machine could not be used, because the installed version of torch does not support it, and the networks are small enough that the CPU is the right place for them anyway. Before the first run I checked that the new code reproduces last night's training exactly when move history is switched off (identical learning logs for 2,000-game PPO, DMC and NFSP runs), and that last night's final networks, loaded on the new machine, give exactly last night's scores for the greedy learners (DMC and the DQN control). The sampled learners came out within 0.02 of last night's numbers but not identical, because on a different machine a tiny numerical difference changes one sampled move and every later random draw shifts with it. For that reason every comparison between greedy and sampled play below uses evaluations made tonight on the same deals.

The evaluation is last night's harness: every deal is played twice with the seats swapped, a deal scores 1 for two wins, 0.5 for a win and a loss, and so on, final scores use 2,000 deals with a 95% confidence interval, and learning-curve points use 500 other deals.

**The best response.** It is the PPO learner with its settings unchanged, started from random weights, except that its opponent is the frozen network instead of itself. It sits in each seat in half of the games and learns only from its own moves. Its learning curve is measured against the frozen network, and its final score against the frozen network uses 2,000 deals. A perfect best response would score at least as much as this one, so the score is a lower bound on exploitability, and a low score can also mean that 400,000 games were not enough to find a network's weaknesses. As a calibration the same best response was also trained against SimpleAgent.

**Move history.** Each of the last 16 moves is encoded as a one-hot over the 38 actions plus one number that says whether the observing player made it, which adds 624 inputs to the 229. Every move in Durak is public, so this adds no hidden information, only memory: without it a learner sees the cards on the table, the discard pile and the cards it knows the opponent holds, but not the order in which things happened. DouZero runs an LSTM over its move history; here the window goes flat into the same two-layer network that every learner uses, so that the input is the only thing that changes.

## 1. Larger budget

RESULTS PENDING.

## 2. Cross-play and best responses

RESULTS PENDING.

## 3. Greedy against sampled

RESULTS PENDING.

## 4. Move history

RESULTS PENDING.

## Limitations

RESULTS PENDING.
