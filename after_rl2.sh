#!/bin/bash
# GRPO v2 (contract reward), then evaluation of the trained adapter with the same prompt (v2)
cd ~/llm-lang-v0
/usr/lib/wsl/lib/nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader -l 5 > runs/grpo_v2/nvidia_smi.csv 2>&1 &
SMI=$!
.venv/bin/python train_grpo.py --reward v2 --ask_contracts --out runs/grpo_v2 --max_steps 400 --time_limit_min 100 > logs/train_grpo_v2.log 2>&1
kill $SMI
[ -d runs/grpo_v2/final ] || { echo "TRAINING_FAILED"; exit 1; }
.venv/bin/python evaluate.py --langs veri --split test --adapter runs/grpo_v2/final --tag rl2 --ask_contracts
.venv/bin/python evaluate.py --langs veri --split train --adapter runs/grpo_v2/final --tag rl2 --ask_contracts
echo AFTER_RL2_DONE
