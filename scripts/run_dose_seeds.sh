#!/bin/sh
# Exploration: two more pilot seeds at uncertainty levels 4 and 3, where the point estimates cross.
PY=./.venv/Scripts/python
export GBRACE_VIEW=short
mkdir -p runs/logs
rm -f runs/logs/dose_seeds.done
for n in 4 3; do
  for s in 1 2; do
    $PY -m gbrace.ppo --name r${n}x_s$s --steps 120e6 --noise $n --seed $s > runs/logs/r${n}x_s$s.log 2>&1
    $PY scripts/evaluate.py --split valid --method ppo --model runs/r${n}x_s$s/best.pt --noise $n --tag ppo_x${n}_s$s > runs/logs/validn_ppo_x${n}_s$s.log 2>&1
  done
  echo done > runs/logs/dose_seeds$n.done
done
echo done > runs/logs/dose_seeds.done
