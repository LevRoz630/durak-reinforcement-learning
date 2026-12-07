# Overnight research state

## Stage
Stage 1 (engine), started 21:15 UTC 7 Dec. Run 1.

## Done so far
- uv venv (.venv, Python 3.12, CPU torch, numba, pytest, pypdf, scipy) created; `.venv/` and `runs/` ignored.
- Read engine, obs encoder, DQN loop, legacy engine.

## Running jobs
(none)

## Next action
Rewrite `src/engine/fast_game_state.py` with corrected rules (bout cap at bout start, pick-up throw-ins, draws, public-info tracking), new observation, fuzz test, legacy comparison, docs/rules.md, speed measurement.

## Decisions (with reasons)
- Engine stays pure Python on Python ints (not numpy scalars) with the existing FastGame API. Reason: numpy int8 scalar arithmetic is slower than Python ints; the existing "fast" engine was not jitted end to end, and training cost is dominated by the network anyway. Will measure games/s and only port to full njit if needed.
- No Co-Authored-By trailer on commits (task file instruction).

## Time check
21:20 UTC: Stage 1 target 00:00 UTC.
