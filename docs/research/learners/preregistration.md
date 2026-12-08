# Preregistration: learner comparison on 2-player Durak

Written 2026-12-08 about 09:30 UTC, before any main run. Code: branch `research/learners`, the commit that adds this file. Do not edit after the main runs start; changes go into dated amendments at the end.

## Question

Which of four learners (clone SimpleAgent then PPO, DMC, PPO, NFSP) beat the lowest-card SimpleAgent on 2-player Podkidnoy Durak (rules `docs/rules.md`), how fast each one learns per game played, compared with last night's DQN trained against SimpleAgent at the same game budget.

## Shared setup

- Engine `src/engine/fast_game_state.py`; observation `src/engine/obs_encode.py` (229 values, no move history); 38 flat actions (36 cards, stop, pick up) with illegal actions masked for every learner.
- Every network is the DQN control's body: an MLP with 2 hidden layers of 256 units and ReLU. Outputs differ by learner (below).
- All games are played by the batched runner `src/training/runner.py`, which gives game-by-game the same results as the unbatched code (`test/test_runner.py`).
- One process per run, `torch.set_num_threads(1)`, `nice -n 10`, at most 3 runs at once (`scripts/run_queue.py`).

## Game budget and seeds

- **Budget: 400,000 games per run**, the same for every learner. A game counts once whether one seat or both seats learn from it. For clone-then-PPO, the 5,000 SimpleAgent games used for cloning are part of the 400,000.
- Sizing. Measured training throughput per process with 3 to 4 of these processes on the box (smoke tests in `runs/smoke_*`, `runs/smoke2_*`, not committed): DQN control about 20 games/s (its gradient steps dominate), NFSP about 65 to 75, PPO about 160, clone-then-PPO about 200, DMC about 290. One seed of all five learners at 400,000 games is then about 5.6 + 1.5 + 0.7 + 0.55 + 0.4 process-hours. Scheduled in rounds on 3 slots the 15 runs take about 10.5 hours of wall time; with a 1.5x slowdown for the shared box about 16 hours, which ends before 05:00 UTC on 9 Dec if started by about 12:00 UTC.
- **Seeds: 1, 2, 3** (the `--seed` of `training.learn`; it seeds torch, numpy and the deal seeds of the training games).
- Rounds: seed 1 of every learner is started before any seed 2, then seed 2, then seed 3. Order within a round: dqn, nfsp, ppo, dmc, bcppo.

## Learners and hyperparameters

1. **DQN control** (`src/training/dqn_control.py`), opponent **SimpleAgent**, the learner's seat random per game. Last night's settings, unchanged: double DQN, masked targets, Huber loss, gradient clipping 10, Adam lr 2.5e-4, gamma 0.99, replay 200,000, batch 64, learning starts after 2,000 transitions, **one gradient step per 2 agent decisions (ratio 0.5, about 16 to 17 gradient steps per game)**, target sync every 2,000 decisions, epsilon 1.0 to 0.05 linearly over the first 40% of the budget (160,000 games; last night 12,000 of 30,000), then 0.05. Only difference: games are played 32 at a time with the current network, then their transitions are trained on in order, so the acting network can be up to 32 games old. Evaluated greedy.
2. **DMC** (`src/training/dmc.py`), opponent **itself** (current network in both seats, both seats' decisions used). Q(s, a) network with the action one-hot appended to the observation (229 + 38 inputs, 1 output). Target: final outcome of the game for the acting seat (+1 win, 0 draw, -1 loss) for every decision, no bootstrapping, mean squared error. Epsilon-greedy actors with epsilon 0.01 (DouZero). RMSprop lr 1e-4, alpha 0.99, eps 1e-5, gradient clipping 40 (DouZero). 64 games per iteration, each decision used for one gradient pass in shuffled minibatches of 512 (DouZero: 32 unrolls of 100, each sample used about once). No LSTM history (the shared observation has none). Evaluated greedy.
3. **PPO** (`src/training/ppo.py`), opponent **itself** (current policy in both seats, both seats' decisions used; no snapshot pool, because PPO is on-policy and a snapshot opponent's half of the game could not be used). One network with 38 logits and a value output; masked softmax. 128 games per iteration, GAE with gamma 1.0 and lambda 0.95 on the terminal reward, advantages normalised per minibatch, 4 epochs, minibatch 1,024, clip 0.2, entropy coefficient 0.01, value coefficient 0.5, Adam lr 3e-4 (eps 1e-5), gradient norm clip 0.5 (the usual PPO defaults from Schulman et al. 2017 and CleanRL, not tuned). Evaluated as the stochastic policy it is (sampling, fixed sampling seed).
4. **Clone SimpleAgent, then PPO** ("bcppo", `src/training/bc.py` then `ppo.py`). 5,000 SimpleAgent-vs-SimpleAgent games, both seats recorded; the PPO network is trained for 3 epochs (Adam lr 1e-3, minibatch 512) to predict SimpleAgent's move (masked cross-entropy) and the outcome of the game for that seat (value head, squared error). The clone is evaluated at 5,000 games as the first point of the curve; it must score near 0.5 against SimpleAgent (smoke test with 3,000 games: 0.4975). Then PPO exactly as learner 3 (self-play, same hyperparameters) from the clone for the remaining 395,000 games. RL algorithm choice: PPO, because the cloned policy network carries over directly as PPO's actor, and using the same PPO as learner 3 makes the cloned start the only difference between the two. Evaluated sampled.
5. **NFSP** (`src/training/nfsp.py`), opponent **itself** (one NFSP agent with shared networks for both seats, since the game is symmetric). Best response: double DQN Q-network (Huber, gamma 0.99, gradient clipping 10, Adam lr 2.5e-4), replay 200,000, target refresh every 19,200 transitions, epsilon 0.06 to 0.001 linearly over the budget. Average policy: classifier trained with masked cross-entropy (Adam lr 1e-4) on a reservoir buffer of 1,000,000 best-response decisions (paper: 2M, which does not fit the 1 GB per process limit). Anticipatory parameter eta 0.1, drawn per game and seat. One RL and one SL update of minibatch 128 per 64 transitions (paper: 2 per 128), after 1,000 transitions. **Evaluated: the average policy, sampled**, which is NFSP's output.

No hyperparameter was tuned on the smoke tests; they were only used to check that losses behave and scores move, and to measure throughput.

## Checkpoints and metrics

- Learning curve: evaluation at the start, at 0.1%, 0.25%, 0.5%, 1%, 2%, 3% of the budget and then every 5% (400, 1,000, 2,000, 4,000, 8,000, 12,000, 20,000, 40,000, ... 400,000 games; checkpoints land at the first iteration boundary at or after each point). Each checkpoint plays the policy against SimpleAgent on 500 deals (seeds 1,000,000 to 1,000,499), each deal twice with seats swapped. Score: win 1, draw 0.5, loss 0, averaged per deal pair. Every checkpoint's network is kept.
- **Primary metric: final score.** The network at the end of the budget (`last.pt`, no best-checkpoint selection) against SimpleAgent on 2,000 deals (seeds 0 to 1,999, disjoint from the curve deals), seats swapped, with a 95% confidence interval over the 2,000 deal-pair means (normal approximation), as in last night's harness.

## Analysis

1. **Beats SimpleAgent.** Per learner: "beats SimpleAgent" if the CI lower bound of every finished seed is above 0.5; "loses to SimpleAgent" if the CI upper bound of every finished seed is below 0.5; otherwise "not decided". Reported with each seed's score and CI and the mean over seeds.
2. **Learning speed per game.** From the curve of each seed: the first checkpoint (in games, including cloning games) at which the 500-deal score reaches 0.3, 0.4 and 0.5; and the mean score over all checkpoints from 0 to 400,000 games (area under the curve, trapezoids on a linear games axis, divided by the budget). Reported per seed and as the mean over seeds. For clone-then-PPO the curve starts at the clone's score at 5,000 games, so its thresholds are mostly reached at the start; that is reported as such, not as fast RL.
3. **Curves.** Figure with the mean over seeds and a band from the lowest to the highest seed at each checkpoint, games on a log axis and on a linear axis.
4. **Throughput.** Games per second of training per run (from `train_seconds`), reported with the caveat that the box was shared.
5. With 3 seeds, differences between learners are described from the per-seed numbers; no significance tests across learners are planned. Anything beyond the above is exploratory and labelled as such.

## What is committed

`results/learners/`: each run's `train_log.csv`, `final_eval.json` and `config.json`, a summary table and the figures in `results/learners/figures/`. The checkpoints stay in `runs/main_<learner>_s<seed>/`.

## Amendments

(none yet)

### Amendment 1 (2026-12-08 09:20 UTC)

Clerical only: the header says "Written about 09:30 UTC"; it was written between about 09:00 and 09:15 UTC and committed at 09:16:01 UTC (commit 58a8408), a few seconds before the first main run was launched. Nothing else changes.

### Amendment 2 (2026-12-08 09:45 UTC)

The first PPO seed-1 run crashed at about 180,000 games (09:35 UTC): when the number of decisions in an iteration left a final minibatch of a single sample, the per-minibatch advantage standard deviation was NaN, the weights became NaN and sampling failed. Fix (`src/training/ppo.py`): each epoch's shuffled decisions are now split into near-equal minibatches of at most 1,024 (`np.array_split`), so no minibatch is tiny. Nothing else changes; the hyperparameters are as preregistered. The crashed run is not used in any result; its partial curve is kept for the record in `results/learners/crashed/ppo_s1_first_attempt_train_log.csv`. PPO seed 1 is rerun from scratch with the fixed code; clone-then-PPO had not started yet, so all its runs use the fixed code. The rerun goes back into the queue ahead of the remaining seed-1 runs, so the rounds order holds.
