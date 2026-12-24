#!/bin/sh
# Exploration: the dose curve carried on. Uncertainty levels 3 and 4 (fixed before any result at these
# levels), each with the 2 m/s optimiser and a short-view pilot trained at that level. Then the optimiser
# re-planning every 6 h instead of every 3 h, at levels 1 and 2. Waits for the rivals chains to finish.
PY=./.venv/Scripts/python
export GBRACE_VIEW=short
mkdir -p runs/logs
rm -f runs/logs/dose.done
until [ -f runs/logs/blind.done ]; do sleep 60; done
for n in 3 4; do
  $PY scripts/evaluate.py --split valid --method mpc --spread 2 --noise $n --tag mpc_s2_x$n > runs/logs/validn_mpc_s2_x$n.log 2>&1
  $PY -m gbrace.ppo --name r${n}x --steps 120e6 --noise $n > runs/logs/r${n}x.log 2>&1
  $PY scripts/evaluate.py --split valid --method ppo --model runs/r${n}x/best.pt --noise $n --tag ppo_x$n > runs/logs/validn_ppo_x$n.log 2>&1
  echo done > runs/logs/dose$n.done
done
$PY scripts/evaluate.py --split valid --method mpc --spread 2 --noise 1 --replan 2 --tag mpc_s2_6h > runs/logs/validn_mpc_s2_6h.log 2>&1
$PY scripts/evaluate.py --split valid --method mpc --spread 2 --noise 2 --replan 2 --tag mpc_s2_6h_x2 > runs/logs/validn_mpc_s2_6h_x2.log 2>&1
echo done > runs/logs/dose.done
