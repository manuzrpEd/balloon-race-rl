#!/bin/sh
# The standing test, fixed on 2026-12-29 before its flights (docs/METHODS.md): the final run's sighted pilots, rivals shown nearer or further.
PY=./.venv/Scripts/python
export GBRACE_VIEW=short
export GBRACE_NOISE=1
unset GBRACE_BLIND
F="runs/f1_s0/best.pt runs/f1_s1/best.pt"
mkdir -p runs/logs
for sp in ${SPLITS:-valid test}; do
  for r in win dist; do
    for s in 0 1 2; do
      o=runs/rivals/st_${sp}_see_${r}_s$s.json
      [ -f $o ] && continue
      $PY scripts/standing_test.py --a runs/fr_see_${r}_s$s/last.pt --b $F --split $sp --out $o > runs/logs/st_${sp}_see_${r}_s$s.log 2>&1
      echo "$(date '+%m-%d %H:%M') done st_${sp}_see_${r}_s$s" >> runs/logs/standing_progress.log
    done
  done
done
echo "$(date '+%m-%d %H:%M') all done" >> runs/logs/standing_progress.log
