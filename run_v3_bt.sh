#!/bin/bash
# v3 step 2b: constrained decoding WITH BACKTRACKING (budget 8, backtrack.py) for the base model and run 1, at
# four levels (none = validation of the hand-written loop), then the static analysis of the new programs (input
# of step 3: constrained sampling + static selection).
# The GPU is shared with an Ollama service: above 15 GB the watchdog first unloads Ollama models
# (`ollama stop`, allowed by the user), and stops the job only if memory stays above 15 GB.
# Markers: V3BT_STARTED, CD_BASE_DONE, CD_RL1_DONE, STATIC_DONE, V3BT_ALL_DONE, GPU_KILLED, *_FAILED, V3BT_REFUSED.
cd ~/llm-lang-v0
PY=.venv/bin/python
SMI=/usr/lib/wsl/lib/nvidia-smi
used() { $SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
free_ollama() { for m in $(ollama ps 2>/dev/null | awk 'NR>1 {print $1}'); do echo "ollama stop $m at $(used) MiB"; ollama stop "$m"; done; }
watch_gpu() {  # run a command in the background and watch VRAM until it ends
  "$@" & local P=$!
  while kill -0 $P 2>/dev/null; do
    if [ "$(used)" -gt 15000 ]; then
      free_ollama; sleep 5
      if [ "$(used)" -gt 15000 ]; then echo "GPU_KILLED at $(used) MiB"; kill $P; fi
    fi
    sleep 5
  done
  wait $P
}
free_ollama
sleep 3
if [ "$(used)" -gt 4000 ]; then echo "V3BT_REFUSED gpu already uses $(used) MiB"; exit 1; fi
$SMI --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader -l 5 > logs/v3bt_nvidia_smi.csv 2>&1 &
SMIPID=$!
echo V3BT_STARTED
LEVELS=none,syntax,scope,types
watch_gpu $PY constrained.py --model base --levels $LEVELS --backtrack 8 > logs/v3bt_cd_base.log 2>&1 || { echo CD_BASE_FAILED; kill $SMIPID; exit 1; }
echo CD_BASE_DONE
watch_gpu $PY constrained.py --model rl1 --adapter runs/grpo/final --levels $LEVELS --backtrack 8 > logs/v3bt_cd_rl1.log 2>&1 || { echo CD_RL1_FAILED; kill $SMIPID; exit 1; }
echo CD_RL1_DONE
kill $SMIPID
TAGS=""
for m in base rl1; do for l in none syntax scope types; do TAGS="$TAGS v3cd_${m}_${l}bt8_veri_test"; done; done
$PY static_eval.py --tags $TAGS --name v3_cd_bt --workers 24 > logs/static_v3_cd_bt.log 2>&1 || { echo STATIC_FAILED; exit 1; }
echo STATIC_DONE
echo V3BT_ALL_DONE
