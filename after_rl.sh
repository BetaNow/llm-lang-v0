#!/bin/bash
# wait for GRPO to finish, then evaluate the trained adapter on the test tasks (Veri) and the train tasks
cd ~/llm-lang-v0
while pgrep -f "train_grpo.py --max" >/dev/null; do sleep 30; done
pkill -f "nvidia-smi --query-gpu=timestamp" || true
[ -d runs/grpo/final ] || { echo "no final adapter"; exit 1; }
.venv/bin/python evaluate.py --langs veri --split test --adapter runs/grpo/final --tag rl
.venv/bin/python evaluate.py --langs veri --split train --adapter runs/grpo/final --tag rl
echo AFTER_RL_DONE
