# Night 2 state

## Stage

Run 1 (started 18:38 UTC, 12 Dec). Code and preregistration written; launching the job queue on the compute machine.

## Done so far

- Branch `research/night2` from `research/learners`.
- Compute machine set up: repo in `/root/durak` (rsync, no .git), numba 0.68.1 installed, Python 3.11 at `/opt/conda/bin/python` (pip refuses the editable install because pyproject says >=3.12; everything runs with `PYTHONPATH=src` instead). Test suite passes there (36 passed). Last night's 15 final checkpoints copied to `/root/durak/runs/main_*/last.pt`.
- Code: move history (`runner.encode_history`, `hist_len` for PPO and DMC), frozen-policy loader (`training/policies.py`), PPO best response (`training/best_response.py`), cross-play (`scripts/crossplay.py`), queue (`scripts/night2_queue.py`), tests (`test/test_night2.py`, 5 pass).
- Checks: new code reproduces old training logs exactly without history (ppo, dmc, nfsp, 2,000 games); loader reproduces greedy learners' final scores exactly.
- Preregistration `docs/research/night2/preregistration.md` committed.

## Running jobs

(see below once launched)

## Next action

Launch `scripts/night2_queue.py 56` on the compute machine; set up the copy-back.

## Decisions (with reasons)

- CPU only: the RTX 5060 is compute capability 12.0, torch 2.5.1+cu124 cannot run on it (CUDA error on a 10x10 matmul), and the networks are tiny.
- Budgets: DMC 4M (10x), NFSP 2M (5x): measured ~290 and ~80 games/s, so about 4 h and 7 h; NFSP 2M is what fits before analysis must start. 9 h safety time limit.
- Best response = PPO (the fastest learner per game), 400k games, fresh network, one seed per target.
- Move history: flat 16-move window into the same MLP (not an LSTM), so only the input changes.
- Old sampled-policy scores are not exactly reproducible on another machine (differences up to 0.02); greedy vs sampled comparisons use tonight's evaluations on the same deals.

## Time check

18:38 start of run 1; preregistration about 19:10.
