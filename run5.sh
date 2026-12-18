#!/bin/bash
# Run 5 (phase C of v2): GRPO from the run 1 adapter with reward v5 (v1 + 0.1 when the static analyser
# PROVES the specification), then evaluation and static analysis of the new programs.
# The GPU is shared with an Ollama service: above 15 GB the watchdog first unloads Ollama models
# (`ollama stop`, allowed by the user), and stops training only if memory stays above 15 GB.
# Markers on stdout: RUN5_STARTED, GRPO_DONE, EVAL_DONE, STATIC_DONE, RUN5_ALL_DONE, *_FAILED.
cd ~/llm-lang-v0
PY=.venv/bin/python
SMI=/usr/lib/wsl/lib/nvidia-smi
OUT=runs/grpo_5
used() { $SMI --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
free_ollama() { for m in $(ollama ps 2>/dev/null | awk 'NR>1 {print $1}'); do echo "ollama stop $m at $(used) MiB"; ollama stop "$m"; done; }
free_ollama
sleep 3
if [ "$(used)" -gt 4000 ]; then echo "RUN5_REFUSED gpu already uses $(used) MiB"; exit 1; fi
mkdir -p $OUT && echo v1_rl > $OUT/start_tag.txt
$SMI --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader -l 5 > $OUT/nvidia_smi.csv 2>&1 &
SMIPID=$!
echo RUN5_STARTED
$PY train_grpo.py --reward v5 --init_adapter runs/grpo/final --out $OUT --max_steps 400 --time_limit_min 90 \
    > logs/train_grpo_5.log 2>&1 &
TR=$!
while kill -0 $TR 2>/dev/null; do
  if [ "$(used)" -gt 15000 ]; then
    free_ollama; sleep 5
    if [ "$(used)" -gt 15000 ]; then echo "TRAINING_KILLED gpu at $(used) MiB"; kill $TR; fi
  fi
  sleep 5
done
wait $TR
kill $SMIPID
[ -d $OUT/final ] || { echo TRAINING_FAILED; exit 1; }
echo GRPO_DONE
free_ollama
$PY evaluate.py --langs veri --split test --adapter $OUT/final --tag v2_rl5 || { echo EVAL_FAILED; exit 1; }
$PY evaluate.py --langs veri --split train --adapter $OUT/final --tag v2_rl5 || { echo EVAL_FAILED; exit 1; }
echo EVAL_DONE
$PY static_eval.py --tags v2_rl5_veri_test --name v2_rl5_test --workers 24 > logs/static_v2_rl5.log 2>&1 || { echo STATIC_FAILED; exit 1; }
echo STATIC_DONE
echo RUN5_ALL_DONE
