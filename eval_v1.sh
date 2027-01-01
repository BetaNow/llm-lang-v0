#!/bin/bash
# Re-evaluate the base model and the 4 v0 adapters on the v1 test set (frozen before any v1 training).
cd "$(dirname "$0")"
PY=.venv/bin/python
set -e
$PY evaluate.py --langs veri,py --split test --tag v1_base
$PY evaluate.py --langs veri --split test --tag v1_base_p2 --ask_contracts v2
$PY evaluate.py --langs veri --split test --tag v1_base_p3 --ask_contracts v3
$PY evaluate.py --langs veri --split test --adapter runs/grpo/final --tag v1_rl
$PY evaluate.py --langs veri --split test --adapter runs/grpo_v2/final --tag v1_rl2 --ask_contracts v2
$PY evaluate.py --langs veri --split test --adapter runs/sft_warmup/final --tag v1_sft_p3 --ask_contracts v3
$PY evaluate.py --langs veri --split test --adapter runs/grpo_v3/final --tag v1_rl3 --ask_contracts v3
echo EVAL_V1_DONE
