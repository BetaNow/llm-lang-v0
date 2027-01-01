#!/bin/bash
# Phase B of v2 with a GPU watchdog: another program (e.g. an Ollama model) can load onto the same 16 GB card.
# Refuses to start above 4 GB used, and stops phase_b.py if the card goes above 15 GB (WSL2 crash risk).
cd "$(dirname "$0")"
SMI=/usr/lib/wsl/lib/nvidia-smi
used() { $SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
if [ "$(used)" -gt 4000 ]; then echo "PHASE_B_REFUSED gpu already uses $(used) MiB"; exit 1; fi
$SMI --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 10 > logs/phase_b_smi.csv 2>&1 &
SMIPID=$!
.venv/bin/python phase_b.py --arms ${ARMS:-a,b,c,d} $EXTRA > logs/phase_b.log 2>&1 &
PB=$!
while kill -0 $PB 2>/dev/null; do
  if [ "$(used)" -gt 15000 ]; then echo "PHASE_B_KILLED gpu at $(used) MiB" >> logs/phase_b.log; kill $PB; fi
  sleep 5
done
wait $PB; echo "PHASE_B_EXIT $?" >> logs/phase_b.log
kill $SMIPID
