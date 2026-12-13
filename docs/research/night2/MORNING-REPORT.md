# Morning report: night 2 (larger budgets, best responses, greedy play, move history)

The work is on the branch `research/night2` (from `research/learners`), committed on the development box only, because `git push` is refused. The full write-up is `docs/research/night2/findings.md`; every number below is in `results/night2/summary.md` or in a committed `train_log.csv` under `results/night2/runs/`. The plan, with six amendments, is `docs/research/night2/preregistration.md`.

## Status

Everything in the plan ran and has its final evaluation. This report was first written during the night from partial data, because the development box lost access to the compute machine at about 22:10 UTC on 12 Dec. The machine kept working, its queue finished all 705 jobs with none failed at 04:26 UTC on 13 Dec, and Lev copied the results off it and destroyed it that morning (amendment 6). The report and the findings are now rewritten from the full results. The only runs that ended short of their budget are the three NFSP runs, which the preregistered 9-hour cap stopped at about 1,700,000 of 2,000,000 games.

## What was built

- Move history in the observation (`src/training/runner.py`, `encode_history`): the last 16 moves, each a one-hot over the 38 actions plus a flag for who made it (624 extra inputs), switched on with `hist_len` for PPO and DMC. With history off the new code reproduces last night's training logs exactly.
- A loader for frozen final networks (`src/training/policies.py`), played sampled or greedy, and a best-response trainer (`src/training/best_response.py`): a fresh PPO network trained only against one frozen opponent.
- Cross-play of all final networks (`scripts/crossplay.py`), a restartable job queue for the compute machine (`scripts/night2_queue.py`), the analysis and figures (`scripts/analyze_night2.py`), and tests (`test/test_night2.py`).
- No outside code, bots or data were used. DouZero was followed only for the idea of adding the move history.

## What each part showed

**1. Larger budget.** DMC completed its 4,000,000 games and scored 0.696, 0.712 and 0.702 against SimpleAgent on the three seeds, against 0.605, 0.601 and 0.573 after 400,000 games last night. That is the level PPO had after 400,000 games (0.709, 0.693, 0.704), reached with ten times the games. Most of the gain came before 1,000,000 games; the preregistered reading of the last part of training is "mixed" (gains +0.016, -0.020, +0.062), which I read as nearly levelled off. In direct play DMC at 4,000,000 games was level with sampled PPO (0.49 and 0.50, not decided), slightly behind greedy PPO (0.48 and 0.49, also not decided by the rule), and beat every other learner on every seed pairing. NFSP was stopped by the 9-hour cap at about 1,700,000 games and scored 0.245, 0.286 and 0.266, against 0.219, 0.208 and 0.264 last night; its reading is also "mixed" (+0.025, -0.006, +0.043). So four times the games moved NFSP's average policy by a few hundredths at most, and it is still far below every other learner.

**2. Cross-play and best responses.** Every PPO network beat every 400,000-game DMC, DQN-control and NFSP network on all seed pairings; DMC beat the DQN control and NFSP. A fresh PPO best response trained for 400,000 games beat the DQN control (0.85 to 0.99), NFSP's average policy (0.85 to 0.88), SimpleAgent (0.65 to 0.67) and DMC (0.53 to 0.62), but could not reach 0.5 against any PPO network (0.36 to 0.42). With 2,000,000 games (amendment 2) the best responses beat the sampled PPO networks by a few hundredths on every seed (means 0.532 and 0.530), and by the primary score did not beat the greedy ones (means 0.501 and 0.502). Against the others they won about nine games in ten: means 0.923 against DMC, 0.942 against the DQN control and 0.903 against NFSP. The most instructive case is DMC at 4,000,000 games. After 400,000 games the best responses scored only 0.20 to 0.38 against it, and after 2,000,000 games 0.91 to 0.98 (mean 0.947). So ten times the training made DMC as strong as PPO in play but no harder to exploit, and a low best-response score at the small budget meant nothing. The deterministic learners (DMC, DQN control) and NFSP are very exploitable, while PPO is beaten only narrowly.

**3. Greedy play.** Greedy PPO scored slightly higher against SimpleAgent than sampled PPO on all six networks (+0.009 to +0.026; two of the six intervals exclude zero, so not decided by the rule), did at least as well in cross-play, and by the primary score was not exploited by the 2,000,000-game best responses while the sampled networks were. This last comparison is exploratory, and the best response's own greedy score puts five of the six greedy targets just above 0.5, so greedy PPO is at most slightly less exploitable.

**4. Move history.** For DMC, no clear difference (0.604, 0.602, 0.550 against a no-history mean of 0.593), at about half the speed. For PPO, history hurt: 0.649, 0.644, 0.671 against a no-history mean of 0.702, every interval below that mean; the history networks also lost head to head to PPO without history on all 9 pairings and were a little easier for best responses to beat (2,000,000-game means 0.565 sampled and 0.550 greedy, against 0.532 and 0.501 without history). DMC with history was exploitable on every seed at 2,000,000 games (0.626, 0.839, 0.914), on two seeds less than DMC without history, with the best-response curves still rising. This was tested only with a flat 16-move window into the same small network, not with DouZero's LSTM.

## How confident this is

All four parts finished as planned, with 3 seeds and 2,000-deal final evaluations, and the large differences hold on every seed. The weakest point is the question "where do DMC and NFSP level off": the preregistered rule compares 500-deal curve points that move by about 0.03 from chance, and both readings came out mixed. Each best response is one run per target and is only a lower bound on exploitability, and the DMC 4M case shows how much that bound depends on the best response's budget. The reasons offered for the results are interpretation and were not tested.

## Where the files are

- Findings: `docs/research/night2/findings.md`; plan and amendments: `docs/research/night2/preregistration.md`; run log and decisions: `docs/research/night2/STATE.md`.
- Results: `results/night2/summary.md` and `summary.json`; per-run logs and final evaluations in `results/night2/runs/`; cross-play in `results/night2/crossplay/`; NFSP components in `results/night2/nfsp_components/`.
- Figures: `results/night2/figures/` (`budget_curves.png`, `br_best_response.png`, `br2m_best_response.png`, `br_curves.png`, `crossplay.png`, `history_curves.png`).
- Checkpoints committed with `git add -f`: the `last.pt` of the history runs, of the DMC 4M runs (4,000,000 games) and of the NFSP 2M runs (the networks at the cap, about 1,700,000 games).
- Queue log of the compute machine: `results/night2/queue_log.txt`.

## What was left unfinished

- NFSP did not reach 2,000,000 games (stopped by the cap at 1,678,656, 1,709,056 and 1,671,104), and no 2,000,000-game best response was trained against it, as amendment 2 planned.
- Nothing else. The branch is not pushed, because `git push` is refused on the development box.
