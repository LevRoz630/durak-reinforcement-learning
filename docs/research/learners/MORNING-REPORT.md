# Morning report: learner comparison on 2-player Durak

All 15 main runs (5 learners, 3 seeds, 400,000 games each) finished; the last one ended at 22:32 UTC on 8 Dec. Every number here comes from `results/learners/`.

## What was built

The work is on the branch `research/learners`, which starts from `research/simplify`. On that branch the tests passed and the behaviour snapshot was identical.

- `src/training/runner.py` is a batched game runner. It steps hundreds of games at once and makes one network call per step for all games where it is that network's turn. `test/test_runner.py` checks that it gives the same outcome game by game as the old unbatched code. The network against SimpleAgent runs at about 820 games per second, against 135 unbatched.
- Four new learners sit next to the DQN control in `src/training/`: `dmc.py`, `ppo.py`, `bc.py` (cloning, then PPO fine-tuning) and `nfsp.py`. They share the network body, the masking, the runner and the evaluation. `training/learn.py` is the command line entry point.
- `scripts/run_queue.py` runs the 15 main runs (5 learners, 3 seeds, 400,000 games each), at most 3 at a time and in seed rounds. `scripts/analyze_learners.py` collects the results and draws the figures.
- The preregistration in `docs/research/learners/preregistration.md` was committed before the first run. It has two amendments: one clerical, and one for a PPO crash fix (a NaN from a minibatch of one sample).

## What each learner scored

Final score against the lowest-card SimpleAgent on 2,000 seat-swapped deals, with 95% confidence intervals:

- PPO by self-play: 0.709 [0.696, 0.723], 0.693 [0.679, 0.707] and 0.704 [0.689, 0.718] (seeds 1 to 3).
- Clone SimpleAgent, then PPO: 0.692 [0.678, 0.706], 0.705 [0.691, 0.719] and 0.698 [0.684, 0.712] (seeds 1 to 3).
- DMC by self-play: 0.605 [0.590, 0.620], 0.601 [0.586, 0.615] and 0.573 [0.558, 0.588] (seeds 1 to 3).
- NFSP, average policy sampled: 0.219 [0.207, 0.232], 0.208 [0.195, 0.221] and 0.264 [0.250, 0.277] (seeds 1 to 3).
- DQN control against SimpleAgent: seed 1 finished at 0.503 [0.488, 0.519], level with SimpleAgent; its curve peaked at 0.597 at 340,000 games and fell back to about 0.47 to 0.49 over the last 60,000 games. Seed 2 finished at 0.517 [0.502, 0.533], just above SimpleAgent, with its best curve point at the end. Seed 3 finished at 0.411 [0.396, 0.427], clearly below SimpleAgent; its curve never reached 0.5. Under the preregistered rule the DQN control is "not decided", because its seeds disagree: one level, one just above and one below SimpleAgent (mean 0.477).

## What the experiment shows

PPO, clone then PPO and DMC all beat SimpleAgent clearly. PPO learned by far the fastest per game: PPO from scratch first reached 0.5 at 40,000 to 60,000 games and the clone was there from the start, while DMC needed 240,000 to 280,000 games and the DQN control 200,000 (seed 1) and 400,000 (seed 2), and never got there on seed 3. The DQN control, which trains against SimpleAgent itself, ended on average slightly below it, its curves were noisy, with dips late in training, and its three seeds differed more than any other learner's (0.41 to 0.52). It also trains more than ten times slower per second than PPO and DMC, because it takes many small gradient steps per move. Cloning gave PPO a head start of about 20,000 to 40,000 games and made no difference at the end. NFSP's sampled average policy, its preregistered output, loses clearly to SimpleAgent. An exploratory check, not preregistered, found that NFSP's best-response network, played greedily, scores between 0.51 and 0.56 on all three seeds. So NFSP did learn to play, but its average policy lags behind its best response. NFSP aims for a strategy that cannot be exploited, so a score against a single opponent understates what it learned.

## How confident this is

The large gaps (PPO near 0.7, DMC near 0.6, the DQN control near 0.48, NFSP near 0.23) hold on every seed and are far larger than the confidence intervals; the one exception is that DMC's weakest seed (0.573) and the DQN control's strongest (0.517) are closer, though still separated. Small gaps, such as PPO against clone then PPO, cannot be ranked from three seeds. The reasons given for the differences are interpretation and were not tested.

## Where the files are

- Write-up: `docs/research/learners/findings.md`.
- Results: `results/learners/summary.md` and `summary.json`, plus a folder for each run and seed with `train_log.csv`, `final_eval.json` and `config.json`.
- Figures: `results/learners/figures/`.
- Exploratory NFSP check: `results/learners/exploratory/`.
- Run log of decisions: `docs/research/learners/STATE.md`.
- Checkpoints, including each run's final checkpoint, are in `runs/main_<learner>_s<seed>/` and are not committed.

## What was left unfinished

No main run was left unfinished: all 15 ran their full 400,000 games and their 2,000-deal final evaluation, and the preregistered analysis is complete. Some things were not done. The NFSP check of its best response and greedy average policy is exploratory, added after the runs, and is labelled as such. No learner was measured for exploitability (for example by training a fresh best response against it), which is what NFSP aims to minimise, so NFSP is judged here only by a yardstick it is not built for. The PPO policies were evaluated only by sampling, as preregistered, not greedily as well. No learner was tested against any opponent other than SimpleAgent or against each other. The reasons given for the differences between learners are interpretation, not tested. Next steps are listed at the end of `findings.md`.
