#!/bin/sh
# Exploration, rung 4: the same learners with the rivals hidden (rival inputs kept at zero), to separate
# the extra training from learning about rivals. Waits for the rivals chain to finish.
PY=./.venv/Scripts/python
export GBRACE_VIEW=short
export GBRACE_NOISE=1
export GBRACE_BLIND=1
F="runs/r4s/best.pt runs/r4s_s1/best.pt"
mkdir -p runs/logs runs/rivals
rm -f runs/logs/blind.done
until [ -f runs/logs/rivn.done ]; do sleep 60; done
for r in dist win; do
  $PY -m gbrace.rivals --name bb_${r}_s0 --reward $r --init runs/r4s_s2/best.pt --steps 60e6 --field $F --learners 2 --seed 0 > runs/logs/bb_${r}_s0.log 2>&1
  $PY scripts/rivals_eval.py --a runs/bb_${r}_s0/last.pt --b $F --seats 1 --repeats 10 --out runs/rivals/n_blind_${r}_s0_vs_field.json > runs/logs/mixn_blind_${r}_s0.log 2>&1
  $PY scripts/rivals_eval.py --a runs/bb_${r}_s0/last.pt --b $F runs/r5s/best.pt --seats 1 --repeats 10 --out runs/rivals/n_blind_${r}_s0_vs_field3.json > runs/logs/mixn3_blind_${r}_s0.log 2>&1
done
echo done > runs/logs/blind.done
