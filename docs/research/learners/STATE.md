# Learner comparison: state

## Stage
Stage 0 (starting point checks). Run 1 started 2026-12-08 08:57 UTC.

## Done so far
- Read task, simplify result, findings.md, rules.md, engine/eval/training code.

## Running jobs (command, pid, run folder, expected finish)
- pytest on research/simplify: `.venv/bin/python -m pytest -q`, log runs/learners_stage0/pytest.log, ~4 min (started 08:57).
- check_behaviour: `.venv/bin/python scripts/check_behaviour.py`, log runs/learners_stage0/check.log, ~11-15 min (started 08:57).

## Next action
When both pass: create branch research/learners from research/simplify, commit this file, start Stage 1 (batched runner in src/training/runner.py).

## Decisions (with reasons)

## Time check
- Stage targets: Stage 1 done by ~12:00 UTC (3 h after start); main runs start by 16:00 UTC; all runs finish by 05:00 UTC; DONE by 06:40 UTC.
