#!/bin/sh
# Exploration chain: best responses to a fixed, mixed field of pilots, then a second solo pilot.
PY=./.venv/Scripts/python
F="runs/run3/best.pt runs/run4/best.pt"
mkdir -p runs/logs runs/rivals
for r in win dist; do
  $PY -m gbrace.rivals --name br_$r --reward $r --init runs/run3/best.pt --steps 60e6 --field $F --learners 2 > runs/logs/br_$r.log 2>&1
  $PY scripts/rivals_eval.py --a runs/br_$r/last.pt --b $F --seats 1 --repeats 10 --out runs/rivals/br_${r}_vs_field.json > runs/logs/mix_br_$r.log 2>&1
done
echo done > runs/logs/br.done
$PY -m gbrace.ppo --name run6 --steps 120e6 --seed 1 > runs/logs/run6.log 2>&1
$PY scripts/evaluate.py --split valid --method ppo --model runs/run6/best.pt --tag ppo_run6 > runs/logs/valid_ppo_run6.log 2>&1
for r in win dist; do
  $PY scripts/rivals_eval.py --a runs/br_$r/last.pt --b $F runs/run6/best.pt --seats 1 --repeats 10 --out runs/rivals/br_${r}_vs_field3.json > runs/logs/mix3_br_$r.log 2>&1
done
echo done > runs/logs/run6.done
