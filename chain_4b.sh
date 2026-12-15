#!/bin/bash
# run 4b (reward v4, beta 0) right after run 4a finishes successfully
cd ~/llm-lang-v0
while kill -0 $(cat logs/run4a.pid) 2>/dev/null; do sleep 20; done
grep -q AFTER_GRPO_DONE logs/run4a.log || { echo RUN4A_FAILED; exit 1; }
bash run4.sh grpo 4b v4 0
