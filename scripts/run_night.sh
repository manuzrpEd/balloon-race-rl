#!/bin/sh
# Exploration chain. The extra training weather downloads while two rival runs train; then a solo run
# on the larger weather set. Run from the project root.
PY=./.venv/Scripts/python
mkdir -p runs/logs
$PY -m gbrace.download > data/download3.log 2>&1 &
$PY -m gbrace.rivals --name rv_dist --reward dist --init runs/run3/best.pt --steps 30e6 > runs/logs/rv_dist.log 2>&1
$PY -m gbrace.rivals --name rv_win --reward win --init runs/run3/best.pt --steps 30e6 > runs/logs/rv_win.log 2>&1
echo done > runs/logs/rivals.done
wait
$PY -m gbrace.ppo --name run4 --steps 120e6 > runs/logs/run4.log 2>&1
$PY scripts/evaluate.py --split valid --method ppo --model runs/run4/best.pt --tag ppo_run4 > runs/logs/valid_ppo_run4.log 2>&1
echo done > runs/logs/run4.done
