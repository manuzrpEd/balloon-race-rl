#!/bin/sh
# Rerun of the optimiser under uncertainty after the stale-compiled-code fix, plus a repeat of the
# 2 m/s optimiser with the balloon known exactly to check that the earlier numbers stand.
PY=./.venv/Scripts/python
mkdir -p runs/logs
rm -f runs/logs/redo.done
$PY scripts/evaluate.py --split valid --method mpc --spread 2 --noise 1 > runs/logs/validn_mpc_s2.log 2>&1
$PY scripts/evaluate.py --split valid --method mpc --spread 1 --noise 1 > runs/logs/validn_mpc_s1.log 2>&1
$PY scripts/evaluate.py --split valid --method hindsight --noise 1 > runs/logs/validn_hindsight.log 2>&1
$PY scripts/evaluate.py --split valid --method mpc --spread 2 --tag mpc_s2_check > runs/logs/valid_mpc_s2_check.log 2>&1
echo done > runs/logs/redo.done
