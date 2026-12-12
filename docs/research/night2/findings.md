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

All numbers in this section are in `results/night2/summary.md`, made from `results/night2/runs/br_*/final_eval.json` and `results/night2/crossplay/*.json`. Figures: `results/night2/figures/br_best_response.png` and `crossplay.png`.

**Against each other.** Last night's ranking against SimpleAgent holds when the learners play each other, and the gaps get larger. Every PPO network (from scratch or cloned, sampled or greedy) beat every DMC network, every DQN control network and every NFSP network, on all 9 seed pairings of each pair of learners. PPO from scratch, sampled, scored on average 0.63 against DMC, 0.78 against the DQN control and 0.88 against NFSP's average policy. DMC beat the DQN control (0.68) and NFSP (0.75) on every pairing. The DQN control and NFSP were not separated: the DQN control scored 0.54 on average against NFSP, but not every pairing's interval was above 0.5. The two PPO learners could not be told apart in play against each other either: PPO from scratch scored 0.51 on average against clone then PPO, and no pairing was decided either way. So cloning SimpleAgent first changed neither the score against SimpleAgent nor the result of head-to-head play.

**Best responses (400,000 games, preregistered).** A fresh PPO network trained for 400,000 games against a frozen network found large weaknesses in three of the five learners and none in the PPO learners.

- Against the **DQN control** the best response won almost everything: 0.986 [0.982, 0.989] against seed 1, 0.846 [0.834, 0.857] against seed 2 and 0.889 [0.880, 0.899] against seed 3. The DQN control is deterministic and was trained against one opponent only, so once a counter-strategy is found it works every time.
- Against **NFSP's average policy** it scored 0.875, 0.872 and 0.850 (all intervals far above 0.5). This is the policy that NFSP builds to be hard to exploit, but after 400,000 games it is far from that goal: it is weak against everything, and a best response beats it more easily than it beats SimpleAgent.
- Against **SimpleAgent**, the calibration target, it scored 0.668, 0.649 and 0.671, close to what PPO self-play reached against SimpleAgent last night (about 0.70) without ever meeting it.
- Against **DMC** it scored 0.554 [0.539, 0.569], 0.533 [0.518, 0.547] and 0.617 [0.602, 0.632]: DMC is exploitable on every seed, but much less than the DQN control or NFSP.
- Against the **PPO learners** the best response did not reach 0.5 against any of the 12 targets (PPO and clone then PPO, sampled and greedy, 3 seeds each). Its scores ran from 0.362 to 0.424, with a mean of 0.40 against PPO sampled, 0.37 against PPO greedy, 0.41 against clone then PPO sampled and 0.40 against it greedy. So within 400,000 games a fresh learner could not even learn to play as well as the PPO networks, let alone exploit them.

The last point is a limit of the measurement, not proof that PPO cannot be exploited. The best response's learning curves against the PPO targets were still rising when the budget ran out: at 200,000 games they stood between 0.19 and 0.28, and at the end between 0.36 and 0.42. A best response that starts from nothing against a strong opponent wins rarely at first and so learns slowly. That is why amendment 2 added best responses of 2,000,000 games against the same targets; their results are below (RESULTS PENDING).

The greedy and sampled best responses agree closely. The greedy one scored a little higher against most targets, by up to 0.05 (against SimpleAgent seed 2: 0.702 against 0.649), and the verdicts are the same for both.

## 3. Greedy against sampled

Played greedily, always taking their most likely move, the PPO networks scored slightly higher against SimpleAgent than when sampled, but the preregistered rule does not call it decided. For PPO from scratch the greedy-minus-sampled differences, paired on the same 2,000 deals, were +0.022 [+0.007, +0.037], +0.012 [-0.004, +0.028] and +0.009 [-0.006, +0.025] on seeds 1 to 3 (greedy scores 0.727, 0.712 and 0.716). For clone then PPO they were +0.010 [-0.005, +0.026], +0.016 [+0.000, +0.032] and +0.026 [+0.010, +0.041]. All six differences are positive, two of them clearly, and none is larger than 0.03. So sampling costs the PPO networks at most a few hundredths against SimpleAgent, unlike NFSP's average policy, where greedy play scored 0.38 to 0.43 against 0.21 to 0.26 sampled (`results/night2/nfsp_components/nfsp_s*.json`), because NFSP's policy was still spread over many weak moves.

Greedy play did not make the PPO networks easier to exploit at 400,000 best-response games: best responses scored on average 0.37 against PPO greedy and 0.40 against PPO sampled, and 0.40 against clone then PPO greedy and 0.41 sampled, all below 0.5. In cross-play the greedy versions did as well as or slightly better than the sampled ones against every other learner (for example 0.65 against 0.63 for PPO against DMC, and 0.88 for both versions of clone then PPO against NFSP). Whether a longer best response finds that greedy play is more exploitable, as one would expect for a deterministic policy, is part of the 2,000,000-game results (RESULTS PENDING).

## 4. Move history

Numbers from `results/night2/summary.md` (section 4); the history runs are in `results/night2/runs/n2_*hist_s*/`, last night's runs without history in `results/learners/`. Curves: `results/night2/figures/history_curves.png`.

**DMC.** With the last 16 moves added to its input, DMC learned about as it did without them. Its final scores were 0.604 [0.589, 0.619], 0.602 [0.587, 0.617] and 0.550 [0.535, 0.565] on seeds 1 to 3, against 0.605, 0.601 and 0.573 without history (mean 0.593); by the preregistered rule there is no clear difference. The curves had the same shape, with the same plateau near 0.3 and the same second rise: the mean score over the curve was 0.446, 0.442 and 0.443 with history against 0.440, 0.443 and 0.452 without, and the first curve point at or above 0.5 came at 220,000, 260,000 and 260,000 games against 280,000, 260,000 and 240,000. Head to head, DMC with history scored 0.51 on average against DMC without it, with no seed pairing decided either way. The only clear change is cost: on tonight's machine DMC with history trained at about 140 games per second, while the DMC 4M runs without history, running at the same time, managed about 250 (the speeds are rough, because the machine was shared by up to 56 jobs).

**PPO.** For PPO the move history made things worse. Its final scores were 0.649 [0.635, 0.664], 0.644 [0.629, 0.658] and 0.671 [0.657, 0.685], against 0.709, 0.693 and 0.704 without history (mean 0.702); every history seed's interval lies below that mean, so by the preregistered rule history hurts. The comparison holds when last night's PPO networks are re-evaluated tonight on the same machine (0.705, 0.699 and 0.706, section 3), so it is not the small difference between machines. The early part of training was not slower: the first curve point at or above 0.5 came at 60,000, 40,000 and 40,000 games, against 40,000, 40,000 and 60,000 without history. The gap opened later, and the mean score over the curve was 0.598, 0.595 and 0.601 against 0.638, 0.643 and 0.630. Played greedily, the history networks scored 0.667, 0.651 and 0.676, still below PPO without history. Training was also about half as fast per second (about 100 games per second on tonight's machine). Head to head the history networks lost too. PPO with history, sampled, scored on average 0.45 against PPO without history (sampled) and lost on all 9 seed pairings; played greedily it scored 0.45 against PPO played greedily, again losing on all 9. It still beat DMC (0.59), DMC with history (0.57), the DQN control (0.74) and NFSP (0.85) on every pairing, so history moved PPO down a little but not out of first place among the other learners. Best responses against the history networks: RESULTS PENDING.

One likely reason, not tested: the 624 history inputs triple the size of the input while the hidden layers stay at 256 units, and most of what the history says is already in the observation (the cards on the table, the discard pile and the cards known to be in the opponent's hand). The network then has to learn to ignore a large, mostly redundant input, which may slow PPO's later, finer improvements. DouZero used an LSTM and a much larger network, so this result says nothing about history in that setting.

## Limitations

- Each best response is one PPO run with one seed against each target network. Its score is a lower bound on how exploitable the target is, and only as good as PPO's search: a different learner, more games or tuned settings could find weaknesses that this one missed. A score below 0.5 means that this best response did not find a weakness, not that none exists.
- The best response uses PPO, the learner that also produced the strongest targets. It may share their blind spots, which would make the PPO targets look harder to exploit than they are.
- Each comparison of learners rests on three training seeds. Differences of a few hundredths between learners, or between one seed and another, are within the spread between seeds and are not ranked.
- Speeds in games per second were measured on a shared machine running up to 56 jobs at once, so they are rough and only comparable between runs that ran at the same time.
- Sampled play is not exactly reproducible across machines (see How it was run), so last night's sampled scores and tonight's differ by up to 0.02. Comparisons that need more precision than that use tonight's evaluations on the same deals.
- Move history was tested in one form only: a flat window of 16 moves into the shared two-layer network. An LSTM, a larger network or a longer window could give a different result, as could other settings for the learners, which were left at last night's values.
- RESULTS PENDING: limits that depend on the larger-budget runs (in particular whether NFSP reached its full budget).
