#!/bin/sh
# Exploration: a pilot without the longer forecast view (the inputs of the earlier 148-input pilots),
# trained and flown with the uncertain balloon and air.
PY=./.venv/Scripts/python
export GBRACE_VIEW=short
mkdir -p runs/logs
rm -f runs/logs/r4s.done
$PY -m gbrace.ppo --name r4s --steps 120e6 --noise 1 > runs/logs/r4s.log 2>&1
$PY scripts/evaluate.py --split valid --method ppo --model runs/r4s/best.pt --noise 1 --tag ppo_r4s > runs/logs/validn_ppo_r4s.log 2>&1
$PY scripts/evaluate.py --split valid --method ppo --model runs/r4s/best.pt --tag ppo_r4s > runs/logs/valid_ppo_r4s.log 2>&1
echo done > runs/logs/r4s.done
