#!/bin/bash
# Usage: scripts/launch.sh cut_h2_s<S> bash scripts/cut_h2.sh <S> <EPISODE>
# Kills training run h2_s<S> as soon as its train_log.csv has the row for <EPISODE> (preregistration amendment 2).
s=$1; ep=$2
pid=$(cat runs/h2_s$s/pid)
while kill -0 $pid 2>/dev/null; do
  if grep -q "^$ep," runs/h2_s$s/train_log.csv; then
    sleep 5  # let best.pt finish saving (saved right after the row is flushed)
    kill $pid; echo "cut h2_s$s at episode $ep $(date -u)"; exit 0
  fi
  sleep 20
done
echo "h2_s$s exited before episode $ep $(date -u)"
