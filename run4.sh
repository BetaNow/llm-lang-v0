#!/bin/bash
# Run 4 (one variant per call): GRPO from the self-generated warm-up, then evaluation on the v1 benchmark.
#   bash run4.sh warmup                      # gen_warmup.py + sft_warmup.py + evaluation (once)
#   bash run4.sh grpo <name> <reward> <beta> # e.g. grpo 4a v3 0 ; grpo 4b v4 0 ; grpo 4c v4 0.04
# Markers on stdout: *_DONE / *_FAILED. Budget: GRPO stops after 90 minutes.
cd "$(dirname "$0")"
PY=.venv/bin/python
SMI=/usr/lib/wsl/lib/nvidia-smi
WU=runs/sft_warmup_v4
if [ "$1" = warmup ]; then
  $PY gen_warmup.py --out data/warmup_v1.json > logs/gen_warmup_v1.log 2>&1 || { echo GEN_FAILED; exit 1; }
  echo GEN_DONE
  $PY sft_warmup.py --data data/warmup_v1.json --out $WU > logs/sft_warmup_v4.log 2>&1
  [ -d $WU/final ] || { echo SFT_FAILED; exit 1; }
  echo SFT_DONE
  $PY evaluate.py --langs veri --split test --adapter $WU/final --tag v1_sft4 --ask_contracts v3 || { echo EVAL_FAILED; exit 1; }
  $PY evaluate.py --langs veri --split train --adapter $WU/final --tag v1_sft4 --ask_contracts v3 || { echo EVAL_FAILED; exit 1; }
  echo WARMUP_ALL_DONE
  exit 0
fi
if [ "$1" = grpo ]; then
  NAME=$2; REWARD=$3; BETA=$4; OUT=runs/grpo_$NAME
  mkdir -p $OUT && echo v1_sft4 > $OUT/start_tag.txt
  $SMI --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader -l 5 > $OUT/nvidia_smi.csv 2>&1 &
  SMIPID=$!
  echo GRPO_STARTED
  $PY train_grpo.py --reward $REWARD --beta $BETA --ask_contracts v3 --init_adapter $WU/final \
      --out $OUT --max_steps 400 --time_limit_min 90 > logs/train_grpo_$NAME.log 2>&1
  kill $SMIPID
  [ -d $OUT/final ] || { echo TRAINING_FAILED; exit 1; }
  echo GRPO_DONE
  $PY evaluate.py --langs veri --split test --adapter $OUT/final --tag v1_rl$NAME --ask_contracts v3 || { echo EVAL_FAILED; exit 1; }
  $PY evaluate.py --langs veri --split train --adapter $OUT/final --tag v1_rl$NAME --ask_contracts v3 || { echo EVAL_FAILED; exit 1; }
  echo AFTER_GRPO_DONE
  exit 0
fi
echo "usage: run4.sh warmup | grpo <name> <reward> <beta>"; exit 2
