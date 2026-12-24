#!/bin/sh
# Question 3: what the closed airspaces cost. The 2 m/s optimiser on the validation launches with the
# eastern airspaces open, then with every airspace open (balloon known exactly).
PY=./.venv/Scripts/python
mkdir -p runs/logs
rm -f runs/logs/airspace.done
$PY scripts/evaluate.py --split valid --method mpc --spread 2 --rules open_east > runs/logs/valid_east_mpc_s2.log 2>&1
$PY scripts/evaluate.py --split valid --method mpc --spread 2 --rules open > runs/logs/valid_open_mpc_s2.log 2>&1
echo done > runs/logs/airspace.done
