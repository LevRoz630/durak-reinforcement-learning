#!/bin/bash
# Usage: scripts/launch.sh eval_hard_stop bash scripts/eval_hard_stop.sh 06:10
# Preregistration amendment 4: at the given UTC time, stop any Part B final evaluation still running.
target=$(date -u -d "$1" +%s); now=$(date -u +%s)
[ $target -le $now ] && target=$((target + 86400))
sleep $((target - now))
for s in 1 2 3; do
  w=$(cat runs/after_h2_s$s/pid)
  found=0
  for c in $(pgrep -P $w); do
    if grep -qa "B_h2_s$s" /proc/$c/cmdline 2>/dev/null; then
      kill $c; found=1; echo "hard stop: killed B eval s$s (pid $c) $(date -u)"
    fi
  done
  [ $found = 0 ] && echo "hard stop: B eval s$s not running (exists: $(ls results/main/B_h2_s$s.json 2>/dev/null || echo no)) $(date -u)"
done
