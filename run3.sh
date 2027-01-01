#!/bin/bash
# Run 3: supervised warm-up on hand-written contracts (half of the training tasks), evaluation,
# then GRPO with reward v3 starting from the warm-up adapter, then evaluation.
cd "$(dirname "$0")"
PY=.venv/bin/python
$PY sft_warmup.py --out runs/sft_warmup > logs/sft_warmup.log 2>&1
[ -d runs/sft_warmup/final ] || { echo "SFT_FAILED"; exit 1; }
echo SFT_DONE
$PY evaluate.py --langs veri --split test --adapter runs/sft_warmup/final --tag sft_p3 --ask_contracts v3 || { echo EVAL_FAILED; exit 1; }
$PY evaluate.py --langs veri --split train --adapter runs/sft_warmup/final --tag sft_p3 --ask_contracts v3 || { echo EVAL_FAILED; exit 1; }
echo SFT_EVAL_DONE
mkdir -p runs/grpo_v3 && echo sft_p3 > runs/grpo_v3/start_tag.txt
/usr/lib/wsl/lib/nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader -l 5 > runs/grpo_v3/nvidia_smi.csv 2>&1 &
SMI=$!
echo GRPO_STARTED
$PY train_grpo.py --reward v3 --ask_contracts v3 --init_adapter runs/sft_warmup/final --out runs/grpo_v3 --max_steps 400 --time_limit_min 100 > logs/train_grpo_v3.log 2>&1
kill $SMI
[ -d runs/grpo_v3/final ] || { echo "TRAINING_FAILED"; exit 1; }
echo GRPO_DONE
$PY evaluate.py --langs veri --split test --adapter runs/grpo_v3/final --tag rl3 --ask_contracts v3
$PY evaluate.py --langs veri --split train --adapter runs/grpo_v3/final --tag rl3 --ask_contracts v3
echo AFTER_RL3_DONE
