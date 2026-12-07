#!/bin/bash
# Usage: scripts/launch.sh after_h2_s<S> bash scripts/after_h2.sh <S>
# Waits for training run h2_s<S> to exit, copies its logs to results/main, then runs
# the preregistered Part B final evaluation (same process slot, so heavy count stays 3).
s=$1
pid=$(cat runs/h2_s$s/pid)
while kill -0 $pid 2>/dev/null; do sleep 60; done
echo "training h2_s$s ended $(date -u)"
cp runs/h2_s$s/train_log.csv results/main/h2_s${s}_train_log.csv
cp runs/h2_s$s/summary.json results/main/h2_s${s}_summary.json || echo "no summary.json (run did not finish cleanly)"
if [ -f runs/h2_s$s/best.pt ]; then
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  python -m evaluation.evaluate dqn:runs/h2_s$s/best.pt+egfast simple+egfast 2000 100000 results/main/B_h2_s$s.json
  echo "eval done $(date -u)"
else
  echo "no best.pt"
fi
