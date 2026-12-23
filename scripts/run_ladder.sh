#!/bin/sh
# Exploration chain for the ladder: the optimiser and a learned pilot with the richer forecast view,
# first with the uncertain balloon and air (rung 3), then with the balloon known exactly (rung 2).
PY=./.venv/Scripts/python
mkdir -p runs/logs
$PY scripts/evaluate.py --split valid --method mpc --spread 2 --noise 1 > runs/logs/validn_mpc_s2.log 2>&1
$PY -m gbrace.ppo --name r3 --steps 120e6 --noise 1 > runs/logs/r3.log 2>&1
$PY scripts/evaluate.py --split valid --method ppo --model runs/r3/best.pt --noise 1 --tag ppo_r3 > runs/logs/validn_ppo_r3.log 2>&1
echo done > runs/logs/r3.done
$PY -m gbrace.ppo --name r2 --steps 120e6 > runs/logs/r2.log 2>&1
$PY scripts/evaluate.py --split valid --method ppo --model runs/r2/best.pt --tag ppo_r2 > runs/logs/valid_ppo_r2.log 2>&1
echo done > runs/logs/r2.done
$PY scripts/evaluate.py --split valid --method mpc --spread 1 --noise 1 > runs/logs/validn_mpc_s1.log 2>&1
$PY scripts/evaluate.py --split valid --method hindsight --noise 1 > runs/logs/validn_hindsight.log 2>&1
echo done > runs/logs/ladder.done
