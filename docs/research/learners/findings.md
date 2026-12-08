# Findings: which learners beat SimpleAgent on 2-player Durak

DRAFT. The main runs are still running; sections marked (pending) are filled in from committed results files once the runs finish. No number in this file comes from anywhere other than `results/learners/`.

## The experiment in one paragraph

Five learners trained on 2-player Podkidnoy Durak (rules in `docs/rules.md`) for 400,000 games each, three seeds each, with the same observation (229 numbers describing the player's view, no move history), the same 38 masked actions and the same network size (two hidden layers of 256 units). Every learning curve point plays the learner against the lowest-card SimpleAgent on 500 deals, each deal twice with the seats swapped; the final score uses 2,000 fresh deals. A score of 0.5 means level with SimpleAgent. The plan, written before the runs, is `docs/research/learners/preregistration.md`.

## How each learner learns

**DQN control.** This is last night's learner with its settings unchanged. It plays against SimpleAgent and learns a value for each of the 38 actions in a state: how much reward it expects if it plays that action and then plays its best afterwards. Its target for a move is the reward of the next step plus the discounted value that a slowly updated copy of its own network gives to the next state it sees, so it learns from its own estimates (bootstrapping). It learns off-policy: it samples old moves from a replay memory of the last 200,000 decisions, which were made while it was still exploring at random part of the time. Its policy is deterministic: it plays the action with the highest value. Because it only ever meets SimpleAgent, it learns to exploit that one opponent.

**DMC (Deep Monte Carlo).** DMC also learns a value for a state and an action, but the action is given to the network as an input, and the target is simply how the game ended for the player who made the move (win +1, draw 0, loss -1). There is no bootstrapping: every move of a won game is pushed towards +1 and every move of a lost game towards -1, and the average over many games sorts good moves from bad ones. It plays against itself, both seats with the current network, and almost always picks its best-valued move (1% random). Each game's moves are used once, soon after they are played, so it is nearly on-policy; its policy is deterministic.

**PPO.** PPO learns a policy directly: a probability for each legal move, plus a value estimate of the position. It plays against itself, with the current policy in both seats, and uses both seats' moves. After a batch of 128 games it raises the probability of moves that turned out better than the value estimate expected and lowers the others, but limits how far one update can move the policy (the clipping). It is on-policy: it learns only from games played by the current policy, then throws them away. Its policy is stochastic, and it is evaluated as such, by sampling moves.

**Clone SimpleAgent, then PPO.** First the PPO network is taught to copy SimpleAgent: 5,000 SimpleAgent-against-SimpleAgent games give about 300,000 positions with SimpleAgent's move, and the network learns to predict that move (supervised learning), while its value output learns to predict who won. Then it is trained with exactly the same self-play PPO as the PPO learner. So it starts as a copy of the opponent it is measured against and the question is whether RL can improve on that start. The 5,000 cloning games count toward its 400,000-game budget.

**NFSP (Neural Fictitious Self-Play).** NFSP keeps two networks. The first is a DQN that learns a best response to how NFSP currently plays (off-policy, bootstrapped, deterministic). The second, the average policy, learns by supervised learning to copy what the best-response network did, from a reservoir that holds a uniform sample of all its best-response moves since the start; so it represents the average of all past best responses. In each game each seat uses the best response with probability 0.1 and the average policy otherwise. NFSP's output is the average policy, which is stochastic and is evaluated by sampling. NFSP aims for an approximate Nash equilibrium, a strategy that cannot be exploited by any opponent, not for the strategy that beats SimpleAgent most. A score against a single fixed opponent therefore understates what it learned: an equilibrium strategy only guarantees not to lose on average, and it does not exploit the weaknesses of a particular opponent.

## Results (pending)

Summary table: `results/learners/summary.md`. Figures: `results/learners/figures/curves_log.png`, `curves_linear.png`, `final_scores.png`.

### Interim: seed 1 (written while seeds 2 and 3 run)

This subsection describes seed 1 only, from `results/learners/<learner>_s1/train_log.csv` and `final_eval.json`, so that a write-up exists even if later runs are cut short. It will be replaced by the three-seed results.

PPO seed 1 finished at 0.709 [0.696, 0.723] on the 2,000 final deals. Its curve rose fast: 0.41 at about 20,000 games and 0.58 at about 40,000, passed 0.6 by 60,000 games, then flattened and crept up to between 0.68 and 0.70 over the remaining 340,000 games. Almost all of its gain happened in the first 15% of the budget.

Clone then PPO seed 1 finished at 0.692 [0.678, 0.706]. The clone alone scored 0.4865 on the first curve point (5,000 games, all of them cloning games), close to the 0.5 a perfect copy of SimpleAgent would get. Self-play PPO then took it to 0.61 by about 40,000 games and to about 0.69 at the end, the same level PPO from scratch reached. With one seed each, the two are indistinguishable at the end; the clone's head start shows only in the first 40,000 games.

DMC seed 1 finished at 0.605 [0.590, 0.620]. Its curve has a different shape: a quick rise to about 0.3 by 20,000 games, a long plateau around 0.3 that lasted until about 140,000 games, a second rise to about 0.49 by 200,000 games, and a slower climb to 0.55 to 0.60 by the end. It was still improving when the budget ran out.

NFSP seed 1 finished at 0.219 [0.207, 0.232] with its average policy sampled, the preregistered metric, so it loses clearly to SimpleAgent. Its curve rose slowly and unevenly, from about 0.14 at 20,000 games to between 0.20 and 0.24 at the end. The exploratory check below shows that this understates what NFSP's networks learned.

The DQN control seed 1 was still running at the time of writing; its last curve point was at 120,000 games.

### Exploratory: which part of NFSP plays well (not preregistered)

NFSP seed 1 finished with a low preregistered score, so after the run I evaluated three policies taken from the same NFSP checkpoints against SimpleAgent, on 1,000 fresh deals with the seats swapped (`results/learners/exploratory/nfsp_s1_components_<games>.json`, made by `scripts/nfsp_diagnostic.py`). At 400,000 games the average policy, sampled as in the main runs, scores 0.214 [0.196, 0.232]. The same average policy played greedily, always taking its most likely move, scores 0.434 [0.411, 0.456]. The best-response network played greedily scores 0.557 [0.536, 0.578], which beats SimpleAgent. At 40,000 games the three scores were 0.145, 0.155 and 0.300, and at 200,000 games 0.196, 0.316 and 0.461, so all three were still improving when the budget ran out.

Interpretation (not tested further): NFSP did learn to play Durak, and its best-response network learned faster than its average policy, which is what the method is built to do. The average policy lags behind for two reasons. It copies a uniform sample of every best-response move since the start of training, so moves from the early, weak best responses still make up much of its data. And it is sampled, so it often plays moves that are only somewhat likely, and in Durak one bad defence or a wasted trump can decide a game. NFSP's convergence to an equilibrium is slow even in small poker games, and 400,000 games of Durak is far from enough for the average to settle.
