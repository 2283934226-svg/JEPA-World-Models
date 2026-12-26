#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ -f test.jsonl ] || [ -f train.jsonl ]; then echo "Use a clean copy of the scripts for a fresh run"; exit 1; fi
bash run.sh lab.py >collection.log 2>&1
bash run.sh visual.py >fit.log 2>&1
bash run.sh ppo.py >ppo.log 2>&1
bash run.sh evaluate.py >eval.log 2>&1
bash run.sh report.py >report.log 2>&1
bash run.sh four.py >audit4.log 2>&1
