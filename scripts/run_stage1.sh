#!/bin/sh
# Stage 1 in one chain: train the learning pilot, then fly every method on the 2025 validation launches.
# Run from the project root. Everything writes to runs/.
PY=./.venv/Scripts/python
mkdir -p runs/logs
$PY -m gbrace.ppo --name run1 --steps 60e6 > runs/logs/run1.log 2>&1
$PY scripts/evaluate.py --split valid --method ppo --model runs/run1/best.pt > runs/logs/valid_ppo.log 2>&1
$PY scripts/evaluate.py --split valid --method hold --level 3 > runs/logs/valid_hold.log 2>&1
for s in 2 0 1 3; do
  $PY scripts/evaluate.py --split valid --method mpc --spread $s > runs/logs/valid_mpc_s$s.log 2>&1
done
$PY scripts/evaluate.py --split valid --method hindsight > runs/logs/valid_hindsight.log 2>&1
echo done > runs/logs/stage1.done
