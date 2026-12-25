#!/bin/sh
# Exploration: fill the dose table to three pilot seeds per level. Two more seeds at level 2, then three
# short-view pilots trained with the balloon known exactly (level 0).
PY=./.venv/Scripts/python
export GBRACE_VIEW=short
mkdir -p runs/logs
rm -f runs/logs/dose_fill.done
for s in 1 2; do
  $PY -m gbrace.ppo --name r2x_s$s --steps 120e6 --noise 2 --seed $s > runs/logs/r2x_s$s.log 2>&1
  $PY scripts/evaluate.py --split valid --method ppo --model runs/r2x_s$s/best.pt --noise 2 --tag ppo_x2_s$s > runs/logs/validn_ppo_x2_s$s.log 2>&1
done
for s in 0 1 2; do
  $PY -m gbrace.ppo --name r0x_s$s --steps 120e6 --seed $s > runs/logs/r0x_s$s.log 2>&1
  $PY scripts/evaluate.py --split valid --method ppo --model runs/r0x_s$s/best.pt --tag ppo_x0_s$s > runs/logs/valid_ppo_x0_s$s.log 2>&1
done
echo done > runs/logs/dose_fill.done
