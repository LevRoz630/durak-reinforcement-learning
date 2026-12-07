#!/bin/bash
# Usage: scripts/launch.sh deadline_kill bash scripts/deadline_kill.sh 04:45
# Preregistration amendment 3: at the given UTC time today/tomorrow, stop any h2 training run still alive.
target=$(date -u -d "$1" +%s); now=$(date -u +%s)
[ $target -le $now ] && target=$((target + 86400))
sleep $((target - now))
for s in 1 2 3; do
  pid=$(cat runs/h2_s$s/pid)
  if kill -0 $pid 2>/dev/null && grep -qa "runs/h2_s$s" /proc/$pid/cmdline 2>/dev/null; then
    last=$(tail -1 runs/h2_s$s/train_log.csv | cut -d, -f1)
    kill $pid; echo "deadline: stopped h2_s$s at last row $last $(date -u)"
  else
    echo "deadline: h2_s$s already ended"
  fi
done
