#!/bin/sh
# Exploration chain: controls for the rivals result, then a larger solo run.
PY=./.venv/Scripts/python
mkdir -p runs/logs runs/rivals
$PY -m gbrace.rivals --name rv_dist_s1 --reward dist --init runs/run3/best.pt --steps 30e6 --seed 1 > runs/logs/rv_dist_s1.log 2>&1
$PY -m gbrace.rivals --name rv_win_s1 --reward win --init runs/run3/best.pt --steps 30e6 --seed 1 > runs/logs/rv_win_s1.log 2>&1
ev() { $PY scripts/rivals_eval.py --a runs/$1/last.pt --b runs/$2/last.pt --seats 1 --repeats 10 --out runs/rivals/$1_vs_$2.json > runs/logs/mix_$1_vs_$2.log 2>&1; }
ev rv_dist_s1 rv_dist
ev rv_dist rv_dist_s1
ev rv_win rv_dist
ev rv_win_s1 rv_dist
ev rv_win rv_dist_s1
ev rv_win_s1 rv_dist_s1
echo done > runs/logs/controls.done
$PY -m gbrace.ppo --name run5 --steps 300e6 --hidden 512 > runs/logs/run5.log 2>&1
$PY scripts/evaluate.py --split valid --method ppo --model runs/run5/best.pt --tag ppo_run5 > runs/logs/valid_ppo_run5.log 2>&1
echo done > runs/logs/run5.done
