#!/bin/bash
# wait for eval_v1.sh, then build the run 4 warm-up
cd ~/llm-lang-v0
while kill -0 $(cat logs/eval_v1.pid) 2>/dev/null; do sleep 20; done
grep -q EVAL_V1_DONE logs/eval_v1.log || { echo EVAL_V1_FAILED; exit 1; }
bash run4.sh warmup
