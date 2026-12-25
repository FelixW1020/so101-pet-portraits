#!/usr/bin/env bash
# Turns the machine off after 20 minutes in which neither the GPU nor the processors did anything: the job
# ended or hangs. The hard limit is separate: `shutdown -h +MAX_MIN`, set at boot by gpu/aws.sh.
idle=0
while sleep 60; do
  gpu=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
  load=$(cut -d. -f1 /proc/loadavg)
  if [ "${gpu:-0}" -lt 5 ] && [ "$load" -lt 1 ]; then idle=$((idle + 1)); else idle=0; fi
  [ $((idle % 5)) -ne 0 ] || [ $idle -eq 0 ] || echo "$(date -u +%H:%M) idle for $idle min"
  [ $idle -lt 20 ] || { echo "$(date -u +%H:%M) idle for 20 min, turning off"; sudo shutdown -h now; }
done
