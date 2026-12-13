# Morning report: night 2 (larger budgets, best responses, greedy play, move history)

The work is on the branch `research/night2` (from `research/learners`), committed on the development box only, because `git push` is refused. The full write-up is `docs/research/night2/findings.md`; every number below is in `results/night2/summary.md` or in a committed `train_log.csv` under `results/night2/runs/`. The plan, with five amendments, is `docs/research/night2/preregistration.md`.

## The main problem of the night

At about 22:10 UTC on 12 Dec the rented compute machine (vast.ai, `ssh -p 51603 root@62.107.25.205`) started refusing the development box's SSH key (`Permission denied (publickey)`, same host key, so the same machine). The last copy-back that worked was at 22:08. The development box has no vast.ai credentials, so access could not be restored, the jobs could not be stopped, the last results could not be copied, and **the machine could not be destroyed from here**. It stops itself at 08:30 UTC on 13 Dec; please check in the vast.ai console that it did, and destroy it there. Amendment 4 (written at 22:55, before the findings) fixed how to report from the data copied by 22:08, and that is what the findings do. Access was retried every 15 minutes all night and every minute from 06:00 to 06:15 UTC; it never came back, so no results after 22:08 exist on this box. The copy-back loop was stopped at 06:15.

## What was built

- Move history in the observation (`src/training/runner.py`, `encode_history`): the last 16 moves, each a one-hot over the 38 actions plus a flag for who made it (624 extra inputs), switched on with `hist_len` for PPO and DMC. With history off the new code reproduces last night's training logs exactly.
- A loader for frozen final networks (`src/training/policies.py`), played sampled or greedy, and a best-response trainer (`src/training/best_response.py`): a fresh PPO network trained only against one frozen opponent.
- Cross-play of all final networks (`scripts/crossplay.py`), a restartable job queue for the compute machine (`scripts/night2_queue.py`), the analysis and figures (`scripts/analyze_night2.py --stopped`), and tests (`test/test_night2.py`).
- No outside code, bots or data were used. DouZero was followed only for the idea of adding the move history.

## What each part showed

**1. Larger budget (unfinished).** DMC reached 3,000,000 of its 4,000,000 games before access was lost. It rose from about 0.59 at 400,000 games to between 0.63 and 0.67 at 1,000,000 against SimpleAgent and then wandered: its last three curve points averaged 0.684, 0.694 and 0.627 on the three seeds. The preregistered reading is "mixed" (gains +0.043, +0.084, -0.038), which I read as DMC levelling off somewhere around 0.63 to 0.70, near PPO's 400,000-game level, after many more games. NFSP was too slow on the shared machine (about 45 games per second) and reached only 500,032 of 2,000,000 games, scoring 0.20 to 0.24, no better than last night; where NFSP levels off is not answered.

**2. Cross-play and best responses.** Every PPO network beat every DMC, DQN-control and NFSP network on all seed pairings; DMC beat the DQN control and NFSP. A fresh PPO best response trained for 400,000 games beat the DQN control (0.85 to 0.99), NFSP's average policy (0.85 to 0.88), SimpleAgent (0.65 to 0.67) and DMC (0.53 to 0.62), but could not reach 0.5 against any PPO network (0.36 to 0.42). With 2,000,000 games (amendment 2) the best responses beat the sampled PPO networks by a few hundredths on every seed (means 0.532 and 0.530), and did not beat the greedy ones (means 0.501 and 0.502). The 2,000,000-game best responses against DMC, the DQN control and NFSP did not finish, but their curves were already near 0.9 at 1,200,000 to 1,600,000 games: against DMC 0.88 to 0.93, far above the 400,000-game scores. So the deterministic learners (DMC, DQN control) and NFSP are very exploitable, while PPO is beaten only narrowly.

**3. Greedy play.** Greedy PPO scored slightly higher against SimpleAgent than sampled PPO on all six networks (+0.009 to +0.026; two of the six intervals exclude zero, so not decided by the rule), did at least as well in cross-play, and was not exploited by the 2,000,000-game best responses while the sampled networks were.

**4. Move history.** For DMC, no clear difference (0.604, 0.602, 0.550 against a no-history mean of 0.593), at about half the speed. For PPO, history hurt: 0.649, 0.644, 0.671 against a no-history mean of 0.702, every interval below that mean; the history networks also lost head to head to PPO without history on all 9 pairings and were a little easier for best responses to beat. This was tested only with a flat 16-move window into the same small network, not with DouZero's LSTM.

## How confident this is

Parts 2 (400,000-game best responses, cross-play), 3 and 4 finished as planned, with 3 seeds and 2,000-deal final evaluations; the large differences hold on every seed. The 2,000,000-game best responses against the PPO networks finished; the others are unfinished curve points of 500 deals and are labelled so. Part 1 has no final evaluations at all, only curve points, so it is the weakest part. Each best response is one run per target and is only a lower bound on exploitability. The reasons offered for the results are interpretation and were not tested.

## Where the files are

- Findings: `docs/research/night2/findings.md`; plan and amendments: `docs/research/night2/preregistration.md`; run log and decisions: `docs/research/night2/STATE.md`.
- Results: `results/night2/summary.md` and `summary.json`; per-run logs and final evaluations in `results/night2/runs/`; cross-play in `results/night2/crossplay/`; NFSP components in `results/night2/nfsp_components/`.
- Figures: `results/night2/figures/` (`budget_curves.png`, `br_best_response.png`, `br2m_best_response.png`, `br_curves.png`, `crossplay.png`, `history_curves.png`).
- Checkpoints committed with `git add -f`: the history runs' `last.pt`, and the DMC 4M and NFSP 2M `last.pt` files, which hold the networks at 3,000,000 and 500,032 games, not the planned finals.

## What was left unfinished

- The DMC 4M and NFSP 2M runs (no final evaluation), and the best responses and cross-play planned for their final networks (never run).
- The 2,000,000-game best responses against DMC, the DQN control, NFSP and the history networks (curves only).
- Whatever ran on the compute machine after 22:10 is on that machine until it stops at 08:30 UTC and was not copied back.
- The compute machine was not destroyed by me (no access); it stops itself at 08:30 UTC.
