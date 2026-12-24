#!/bin/sh
# Exploration, rung 4: races with rivals with the uncertain balloon and air, short-view pilots.
# Field: two solo pilots (r4s, r4s_s1). The learner starts from a third (r4s_s2) and flies 2 of 8 seats,
# rewarded for winning or for distance. Each is then scored as one outsider among seven field pilots,
# first against the training field, then against a field that includes a pilot it never met (r5s).
PY=./.venv/Scripts/python
export GBRACE_VIEW=short
export GBRACE_NOISE=1
F="runs/r4s/best.pt runs/r4s_s1/best.pt"
mkdir -p runs/logs runs/rivals
rm -f runs/logs/rivn.done
score() {  # name, model
  $PY scripts/rivals_eval.py --a $2 --b $F --seats 1 --repeats 10 --out runs/rivals/n_$1_vs_field.json > runs/logs/mixn_$1.log 2>&1
  $PY scripts/rivals_eval.py --a $2 --b $F runs/r5s/best.pt --seats 1 --repeats 10 --out runs/rivals/n_$1_vs_field3.json > runs/logs/mixn3_$1.log 2>&1
}
score control runs/r4s_s2/best.pt
for run in win:0 dist:0 win:1; do
  r=${run%%:*}; s=${run##*:}
  $PY -m gbrace.rivals --name bn_${r}_s$s --reward $r --init runs/r4s_s2/best.pt --steps 60e6 --field $F --learners 2 --seed $s > runs/logs/bn_${r}_s$s.log 2>&1
  score ${r}_s$s runs/bn_${r}_s$s/last.pt
done
echo done > runs/logs/rivn.done
