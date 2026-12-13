# Night 2 state

## Stage

**FINISHED WITH FULL RESULTS (13 Dec, about 11:15 UTC).** The compute machine kept running after access was lost; its queue finished all 705 jobs (0 failed) at 04:26 UTC on 13 Dec. Lev copied `/root/durak/runs/` off it, the copy was merged into `runs/` here at about 10:40 UTC, and the machine has been destroyed. Done in this run: amendment 6; `scripts/analyze_night2.py --collect` rerun without `--stopped`; findings and MORNING-REPORT rewritten from the full results; final `last.pt` of DMC 4M (4,000,000 games) and NFSP 2M (at the cap) committed. Nothing is open. `git push` is refused here, so the branch is local only.

Check of the plan against the files: all 705 queue jobs have their output file (12 training runs, 39 best responses at 400k, 36 at 2M, 6 NFSP component evaluations, 612 cross-play files). All 87 runs under `results/night2/runs/` have a `final_eval.json`. Runs whose final evaluation is not at the full budget: `n2_nfsp2m_s1` (1,678,656 games), `n2_nfsp2m_s2` (1,709,056), `n2_nfsp2m_s3` (1,671,104), stopped by the 9 h cap (amendment 3). None is missing.

Decisions in this run:
- `results/night2/runs/` had never been committed (the `runs/` line in `.gitignore` matches it too). Added with `git add -f`, said in amendment 6. Reason: the findings cite those files as committed.
- The games column for the NFSP runs now shows `games_trained` from `final_eval.json`, not the last curve point, because the final network is later than the last curve point.
- The queue log and status are copied to `results/night2/queue_log.txt` and `queue_status.txt`, because the documents cite the job count and finish time.
- Findings now say that the best response's greedy score puts five of six greedy PPO targets just above 0.5 at 2M. This was already in the data of the first version, whose sentence "the verdicts are the same for both" was only true at 400k.
- No evaluation or training was run on this box, only collection, analysis and figures.

Headline changes: DMC 4M finals 0.696, 0.712, 0.702 (level with PPO at 400k, reading mixed); NFSP at about 1.7M games 0.245, 0.286, 0.266 (reading mixed, was "not computable"); 2M best responses vs DMC 4M 0.913 to 0.979 although the 400k ones scored 0.20 to 0.38; all 2M best responses finished.

Everything below is the log of the night as it was written then, kept for the record. Its Next action section no longer applies.

**FINISHED (run 33, 06:15 UTC): access never returned; finishing done without access, copy-back loop stopped, DONE created. Compute machine not destroyed (no access); it stops itself at 08:30 UTC.** **Runs 5-32 (22:51 to 05:45 UTC): SSH still refused each time, copy-back loop alive (FAILED 22:23 through 05:38); nothing changed.** Run 4 (22:47-22:50 UTC): SSH still refused. Findings and MORNING-REPORT written from local data under amendment 4 (complete, committed).** Amendment 5 (clerical): NFSP 2M gain not computable (comparison points before game 0). Analysis script now lists unfinished 2M BRs with games reached and last curve point. DMC 4M / NFSP 2M `last.pt` (3.0M / 0.5M games) committed. Only open items: regain access (then update) or finish at 06:15 (DONE). Older notes below.

**INCIDENT (run 3, found 22:45 UTC): the compute machine refuses our SSH key since about 22:10** (`Permission denied (publickey)`, host key unchanged, vast.ai banner still shown). Last good copy-back 22:08; everything up to then is in `runs/` locally and collected into `results/night2` (commit "interim snapshot"). No vast.ai credentials on this box, so it cannot be fixed or destroyed from here. Amendment 4 (committed 22:55) fixes how to read results if access never returns; `scripts/analyze_night2.py --stopped` applies it (unfinished DMC 4M / NFSP 2M get the amendment-3 gain, labelled stopped early). The copy-back loop keeps retrying every 15 min (log shows FAILED while access is lost).

End of run 2 (about 21:30 UTC). Done in run 2: history cross-play (all 9 pairings per pair) and 400k BRs vs history finals, both committed and written into findings section 4; limitations drafted; new figure `br_curves.png` (BR learning curves, 400k and 2M); budget figure x axis fixed; 2M BRs vs SimpleAgent committed (mean 0.743) and written into section 2. Still running: 2M BRs vs PPO targets (1.7M at 21:21, done about 21:50), vs DMC/DQN/NFSP/history (0.8M-1.2M at 21:21, done about 22:30-23:00), DMC 4M (about 23:10), NFSP 2M (cap about 03:50). Below: state at end of run 1.

End of run 1 (about 20:05 UTC). Parts 2 (400k BRs, cross-play of old finals), 3 (greedy) and 4 (DMC and PPO with history: finals, curves) have committed results and findings text. Still running: cross-play and 400k/2M best responses for the history networks, 2M best responses vs old finals (about 22:00 to 22:30), DMC 4M (about 00:00), NFSP 2M (cap about 03:50 at about 1.5M games, amendment 3).

## Done so far

- Branch `research/night2` from `research/learners`.
- Compute machine set up: repo in `/root/durak` (rsync, no .git), numba 0.68.1 installed, Python 3.11 at `/opt/conda/bin/python` (pip refuses the editable install because pyproject says >=3.12; everything runs with `PYTHONPATH=src` instead). Test suite passes there (36 passed). Last night's 15 final checkpoints copied to `/root/durak/runs/main_*/last.pt`.
- Code: move history (`runner.encode_history`, `hist_len` for PPO and DMC), frozen-policy loader (`training/policies.py`), PPO best response (`training/best_response.py`), cross-play (`scripts/crossplay.py`), queue (`scripts/night2_queue.py`), tests (`test/test_night2.py`, 5 pass).
- Checks: new code reproduces old training logs exactly without history (ppo, dmc, nfsp, 2,000 games); loader reproduces greedy learners' final scores exactly.
- Preregistration `docs/research/night2/preregistration.md` committed 18:47:34, amendments 1 (clerical), 2 (2M-game best responses), 3 (reading of NFSP runs stopped by the cap).
- Results committed (b92b1ae): all 24 400k best responses vs old finals/greedy/simple, cross-play among old finals + DMC+history, greedy vs sampled, NFSP components of old finals, DMC+history runs (with `last.pt`). Findings sections 2 and 3 written (with RESULTS PENDING for the 2M best responses).
- PPO+history: history hurts (0.649, 0.644, 0.671 vs mean 0.702), committed 94025c2; findings para written. DMC+history no clear difference.
- Headline so far: BR(400k) vs DQN 0.85-0.99, vs NFSP avg 0.85-0.88, vs SimpleAgent 0.65-0.67, vs DMC 0.53-0.62, vs every PPO target 0.36-0.42 (BR curves vs PPO still rising, hence amendment 2). PPO beats all other learners head to head on every pairing. Greedy PPO +0.01 to +0.03 over sampled (not decided by the rule). DMC+history: no clear difference (0.604, 0.602, 0.550 vs no-history mean 0.593).

## Running jobs

- **Queue** on compute machine: `cd /root/durak; setsid nohup /opt/conda/bin/python scripts/night2_queue.py 56 > runs/night2_queue/log 2>&1 &`, pid in `/root/durak/runs/night2_queue/queue.pid`. Status line: `cat /root/durak/runs/night2_queue/status`; per-job pids in `runs/night2_queue/pids/`. 699 jobs: 12 training runs, 39 best responses at 400k, 36 best responses at 2M (amendment 2, `runs/br2m_*`), 6 NFSP component evals, 606 cross-play pairs. Jobs whose inputs (new finals) do not exist wait. Safe to restart (done = output file exists). STOP file: `runs/night2_queue/STOP`.
- Expected finish: DMC 4M (`runs/n2_dmc4m_s{1,2,3}`) about 23:15 UTC at 250 games/s; NFSP 2M (`runs/n2_nfsp2m_s*`) about 03:20 UTC at 66 games/s (9 h cap, so 03:50 at the latest); history runs (`runs/n2_ppohist_s*`, `n2_dmchist_s*`) about 20:15 to 20:30; best responses vs old finals (`runs/br_*`) about 19:30 to 20:00; then best responses and cross-play for each new final as it appears (about 30 min after each). 2M best responses vs old finals/greedy/simple started 19:12, about 2.5 to 3 h each (so about 22:00 to 22:30); 2M BRs vs history finals start about 20:05 (done about 23:00); vs DMC 4M finals start about 23:30 (done about 02:30). Queue restarted 19:12 with the new job list (pid file updated).
- **Copy-back** on development: `/opt/workspace/durak-night2/copyback.sh` (pid in `/opt/workspace/durak-night2/copyback.pid`), rsyncs `/root/durak/runs/` to `runs/` every 15 min, log `/opt/workspace/durak-night2/copyback.log`. If it is dead, restart with `setsid nohup /opt/workspace/durak-night2/copyback.sh > /dev/null 2>&1 < /dev/null &`.

- WATCH: at 19:13 with 54 jobs NFSP 2M ran at ~55 games/s (80 when lightly loaded): 2M would take ~10 h, past the 9 h cap (03:47 UTC). If the cap triggers, the run does its final eval at the games reached; write an amendment with the number. Do not add more load before checking the NFSP rate.

## Next action

1. FIRST: `ssh -o ConnectTimeout=20 -o BatchMode=yes -p 51603 root@62.107.25.205 true` and `tail -3 /opt/workspace/durak-night2/copyback.log`.
2. **If still refused and it is before 06:15 UTC:** nothing else to do (findings and report are complete for the local data). Add one line to Time check and end the run. Do not invent work, do not run evaluations on this box.
3. **If access is back:** note the time in an amendment-4 follow-up line in preregistration. Collect: `rsync -az -e "ssh -p 51603" --include='*/' --include='*.json' --include='*.csv' --exclude='*' root@62.107.25.205:/root/durak/runs/ runs/`, also `last.pt` of `n2_dmc4m_s*`, `n2_nfsp2m_s*`; check the queue status/log. Then `.venv/bin/python scripts/analyze_night2.py --collect` (with `--stopped` only for runs that still are unfinished at writing time), commit, and rewrite the affected parts: findings section 1 (DMC 4M finals if `final_eval.json` exists), section 2 and 4 paragraphs on the 2M BRs vs DMC/DQN/NFSP/history (now unfinished curve points), the first paragraph and Limitations bullets about lost access, and MORNING-REPORT (main problem, parts 1-2, unfinished list). If time allows before 06:30, let the queue run BRs/cross-play of DMC 4M finals; otherwise stop them.
4. **Finishing (06:15 at the latest):** if access: create `runs/night2_queue/STOP`, kill jobs, final copy and check, update findings/report, commit, destroy instance (`set -a; . /etc/environment; set +a; vastai destroy instance $CONTAINER_ID --api-key $CONTAINER_API_KEY` on the machine; if refused, `vastai stop instance`, say so in report). Without access: report already says it could not be destroyed. Kill the copy-back loop (`kill $(cat /opt/workspace/durak-night2/copyback.pid)`), commit, then `touch docs/research/night2/DONE` and commit.

## Decisions (with reasons)

- Run 4 (22:50): findings and MORNING-REPORT written now, not at 06:30, so a complete report exists even if no later run regains access. DONE is not created yet because access may return and the jobs on the machine (DMC 4M finals ~23:20, 2M BRs ~00:00) would then give the planned results. No evaluation on the dev box: the task reserves it for editing and analysis.
- Run 4: amendment 5 (NFSP gain not computable), labelled as written after seeing the numbers; the mechanical +0.2 compared against the untrained network.

- Run 3 (22:55): compute access lost; amendment 4 written before the outcome is known, fixing a fallback reading from data copied by 22:08. Chosen over waiting because nobody can restore the key tonight and the findings must be written regardless.

- Run 3: the greedy-vs-sampled gap in 2M-BR exploitability is reported as a consistent pattern across 12 runs, explicitly not a preregistered test.

- CPU only: the RTX 5060 is compute capability 12.0, torch 2.5.1+cu124 cannot run on it (CUDA error on a 10x10 matmul), and the networks are tiny.
- Budgets: DMC 4M (10x), NFSP 2M (5x): measured ~290 and ~80 games/s, so about 4 h and 7 h; NFSP 2M is what fits before analysis must start. 9 h safety time limit.
- Best response = PPO (the fastest learner per game), 400k games, fresh network, one seed per target.
- Move history: flat 16-move window into the same MLP (not an LSTM), so only the input changes.
- Amendment 2 (19:12): 400k best responses against strong targets were still rising fast (BR vs PPO s1: 0.23 at 200k, 0.40 at 360k), so 2M-game best responses were added; 400k stays primary. Not for NFSP 2M (ends too late).
- Old sampled-policy scores are not exactly reproducible on another machine (differences up to 0.02); greedy vs sampled comparisons use tonight's evaluations on the same deals.

## Time check

Run 1: 18:38 start; preregistration committed 18:46; queue launched 18:47; 18:52 all 36 first jobs running, 123 cross-play/eval jobs done, 0 failed. 19:12 amendment 2, queue restarted (54 running). 19:45 amendment 3. 19:58: 380 done, 48 running, 0 failed.

Run 2: 19:58 start; queue healthy (404 done, 48 running, 0 failed). NFSP 2M at 200k games after ~4100 s (~47 games/s, so ~1.5M at the cap, as amendment 3 says). DMC 4M at 1M games after ~3900 s (finish ~23:10). 20:09 history cross-play collected and committed. 20:35 400k BRs vs history finals committed and written into findings section 4. 2M BRs vs PPO targets at 1.1M games at 20:31 (curve 0.44-0.51), so done about 21:40; vs DMC/DQN/NFSP slower (0.5-0.8M at 20:31, so about 23:00+); vs history at 0.4M. 20:42 queue: 465 done, 39 running, 0 pending, 0 failed (machine no longer full). 21:25 2M BRs vs SimpleAgent committed; run 2 ends.

Run 3: 21:21 start; queue healthy (468 done, 36 running, 201 waiting, 0 failed), copy-back alive, disk 5% used. 2M BRs: vs PPO targets 1.7-1.8M (done ~21:50); vs DMC 1.0-1.2M, DQN 0.8-1.1M, NFSP 1.0-1.1M, history 0.8-1.0M (done ~23:00-00:00). DMC 4M at 2.2M after ~9000 s (finish ~23:20). NFSP 2M at 0.3-0.4M after ~9000 s (~44 games/s, so ~1.4M at the 03:47 cap).
21:45 2M BRs vs PPO targets collected and committed, findings sections 2 and 3 written.
22:45 found SSH refused since ~22:10 (copy-back FAILED 22:23, 22:38). Interim snapshot committed, amendment 4 and --stopped flag committed. Run 3 ends ~23:00.

Run 4: 22:47 start; SSH refused (copy-back FAILED since 22:23). By 22:50 (run was quick): summary regenerated with --stopped, amendment 5, last.pt files committed, findings sections 1, 2, 4 and limitations written, MORNING-REPORT written. SSH still refused at 22:50. Run 4 ends.

Run 5: 22:51 start; SSH still refused (id_ed25519 offered, Permission denied publickey), copy-back alive (last ok 22:08, FAILED 22:23, 22:38). No other work per Next action. Run 5 ends 22:53.

Run 6: 23:06 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 22:53). No other work per Next action. Run 6 ends 23:08.

Run 7: 23:22 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 23:08). No other work per Next action. Run 7 ends 23:23.

Run 8: 23:37 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 23:23). No other work per Next action. Run 8 ends 23:38.

Run 9: 23:52 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 23:38). No other work per Next action. Run 9 ends 23:54.

Run 10: 00:08 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 23:53). No other work per Next action. Run 10 ends 00:09.

Run 11: 00:23 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 00:23). No other work per Next action. Run 11 ends 00:24.

Run 12: 00:38 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 00:38). No other work per Next action. Run 12 ends 00:39.

Run 13: 00:53 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 00:53). No other work per Next action. Run 13 ends 00:54.

Run 14: 01:09 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 01:08). No other work per Next action. Run 14 ends 01:10.

Run 15: 01:24 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 01:23). No other work per Next action. Run 15 ends 01:25.

Run 16: 01:39 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 01:38). No other work per Next action. Run 16 ends 01:40.

Run 17: 01:55 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 01:53). No other work per Next action. Run 17 ends 01:56.

Run 18: 02:10 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 02:08). No other work per Next action. Run 18 ends 02:11.

Run 19: 02:25 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 02:23). No other work per Next action. Run 19 ends 02:26.

Run 20: 02:41 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 02:38). No other work per Next action. Run 20 ends 02:42.

Run 21: 02:56 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 02:53). No other work per Next action. Run 21 ends 02:57.

Run 22: 03:11 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 03:08). No other work per Next action. Run 22 ends 03:13.

Run 23: 03:27 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 03:23). No other work per Next action. Run 23 ends 03:28.

Run 24: 03:42 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 03:38). No other work per Next action. Run 24 ends 03:43.

Run 25: 03:57 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 03:53). No other work per Next action. Run 25 ends 03:58.

Run 26: 04:12 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 04:08). No other work per Next action. Run 26 ends 04:14.

Run 27: 04:28 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 04:23). No other work per Next action. Run 27 ends 04:29.

Run 28: 04:43 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 04:38). No other work per Next action. Run 28 ends 04:44.

Run 29: 04:58 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 04:53). No other work per Next action. Run 29 ends 05:00.

Run 30: 05:14 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 05:08). No other work per Next action. Run 30 ends 05:15.

Run 31: 05:29 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 05:23). No other work per Next action. Next run at or after 06:15 must do Finishing step 4 (without access). Run 31 ends 05:30.

Run 32: 05:44 start; SSH still refused (Permission denied publickey), copy-back alive (last ok 22:08, FAILED through 05:38). No other work per Next action. Next run at or after 06:15 must do Finishing step 4 (without access). Run 32 ends 05:46.

Run 33: 06:00 start; SSH still refused (Permission denied publickey), copy-back alive (FAILED through 05:53). Decision: retry SSH every minute until 06:15, then do Finishing step 4 (without access) in this run, so finishing does not depend on another driver start before the 06:30 limit.
06:15 still refused after per-minute retries. Finishing step 4 without access: copy-back loop killed, MORNING-REPORT notes the final retry, DONE created. Run 33 ends 06:16.
