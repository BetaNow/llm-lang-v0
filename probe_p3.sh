#!/bin/bash
# Prompt v3 probe only (no training): base model and run-1 adapter, train and test splits.
cd ~/llm-lang-v0
PY=.venv/bin/python
while kill -0 25122 2>/dev/null; do sleep 10; done   # rl_p3 train eval already running
[ -f results/rl_p3_veri_train.json ] || $PY evaluate.py --langs veri --split train --tag rl_p3 --adapter runs/grpo/final --ask_contracts v3 || { echo PROBE_FAILED; exit 1; }
$PY evaluate.py --langs veri --split test --tag base_p3 --ask_contracts v3 || { echo PROBE_FAILED; exit 1; }
$PY evaluate.py --langs veri --split test --tag rl_p3 --adapter runs/grpo/final --ask_contracts v3 || { echo PROBE_FAILED; exit 1; }
echo PROBE_P3_DONE
