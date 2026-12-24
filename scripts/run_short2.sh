#!/bin/sh
# Exploration: two more seeds of the short-view pilot under uncertainty, then the same comparison with the
# uncertainty doubled (noise 2; result files tagged _x2).
PY=./.venv/Scripts/python
export GBRACE_VIEW=short
mkdir -p runs/logs
rm -f runs/logs/seeds.done runs/logs/x2.done
for s in 1 2; do
  $PY -m gbrace.ppo --name r4s_s$s --steps 120e6 --noise 1 --seed $s > runs/logs/r4s_s$s.log 2>&1
  $PY scripts/evaluate.py --split valid --method ppo --model runs/r4s_s$s/best.pt --noise 1 --tag ppo_r4s_s$s > runs/logs/validn_ppo_r4s_s$s.log 2>&1
done
echo done > runs/logs/seeds.done
$PY scripts/evaluate.py --split valid --method mpc --spread 2 --noise 2 --tag mpc_s2_x2 > runs/logs/validn_mpc_s2_x2.log 2>&1
$PY scripts/evaluate.py --split valid --method mpc --spread 1 --noise 2 --tag mpc_s1_x2 > runs/logs/validn_mpc_s1_x2.log 2>&1
$PY -m gbrace.ppo --name r5s --steps 120e6 --noise 2 > runs/logs/r5s.log 2>&1
$PY scripts/evaluate.py --split valid --method ppo --model runs/r5s/best.pt --noise 2 --tag ppo_r5s_x2 > runs/logs/validn_ppo_r5s_x2.log 2>&1
$PY scripts/evaluate.py --split valid --method ppo --model runs/r4s/best.pt --noise 2 --tag ppo_r4s_x2 > runs/logs/validn_ppo_r4s_x2.log 2>&1
echo done > runs/logs/x2.done
