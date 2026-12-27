#!/bin/sh
# The final results, from scratch, with one command:   sh scripts/run_final.sh
#
# Budget fixed in advance (docs/DECISIONS.md, 2026-12-26): 120 million decisions per solo pilot, 60 million
# race decisions per rival learner, three seeds of everything, short forecast view, optimiser hedged 2 m/s
# and re-planning every 3 hours. Every method is scored on the 2025, 2026 and race-date launches.
# Each finished step leaves a marker in runs/final/done, so the same command resumes after an interruption.
# To start over, delete runs/final, runs/f?_s?, runs/fr_* and the f_ files in runs/eval and runs/rivals.
PY=./.venv/Scripts/python
STEPS=${STEPS:-120e6}
RSTEPS=${RSTEPS:-60e6}
SPLITS=${SPLITS:-"valid test race"}
export GBRACE_VIEW=short
D=runs/final/done
mkdir -p $D runs/logs runs/rivals
rm -f runs/final/all.done

step() {  # marker name, then the command
  m=$1; shift
  [ -f $D/$m ] && return 0
  echo "$(date '+%m-%d %H:%M') start $m" >> runs/final/progress.log
  "$@" > runs/logs/final_$m.log 2>&1 && echo done > $D/$m
  echo "$(date '+%m-%d %H:%M') end   $m" >> runs/final/progress.log
}

fresh() {  # marker name, run folder: a training run that did not finish starts again from an empty folder
  [ -f $D/$1 ] || rm -rf $2
}

solo() {  # uncertainty level: three pilots, each scored on every split
  n=$1
  for s in 0 1 2; do
    fresh train_x${n}_s$s runs/f${n}_s$s
    step train_x${n}_s$s $PY -m gbrace.ppo --name f${n}_s$s --steps $STEPS --noise $n --seed $s
    for sp in $SPLITS; do
      step ppo_${sp}_x${n}_s$s $PY scripts/evaluate.py --split $sp --method ppo --model runs/f${n}_s$s/best.pt --noise $n --tag f_ppo_x${n}_s$s
    done
  done
}

optimiser() {  # uncertainty level
  n=$1
  for sp in $SPLITS; do
    step mpc_${sp}_x$n $PY scripts/evaluate.py --split $sp --method mpc --spread 2 --noise $n --tag f_mpc_x$n
  done
}

# Question 1 at the assumed size of the uncertainty (level 1): pilots, optimiser, hindsight ceiling.
solo 1
optimiser 1
for sp in $SPLITS; do
  step hind_${sp}_x1 $PY scripts/evaluate.py --split $sp --method hindsight --noise 1 --tag f_hind_x1
done

# Question 2: races of eight at level 1. Field: pilots 0 and 1. Learners start from pilot 2 and fly 2 of 8
# seats, rewarded for winning or for distance, seeing the rivals or not. Control: pilot 2 untouched.
F="runs/f1_s0/best.pt runs/f1_s1/best.pt"
export GBRACE_NOISE=1
race_score() {  # name, model
  for sp in valid test; do
    case " $SPLITS " in *" $sp "*) ;; *) continue ;; esac
    step rv_${sp}_$1 $PY scripts/rivals_eval.py --a $2 --b $F --seats 1 --repeats 10 --split $sp --out runs/rivals/f_${sp}_$1.json
  done
}
race_score control runs/f1_s2/best.pt
for see in see blind; do
  if [ $see = blind ]; then export GBRACE_BLIND=1; else unset GBRACE_BLIND; fi
  for r in win dist; do
    for s in 0 1 2; do
      fresh rtrain_${see}_${r}_s$s runs/fr_${see}_${r}_s$s
      step rtrain_${see}_${r}_s$s $PY -m gbrace.rivals --name fr_${see}_${r}_s$s --reward $r --init runs/f1_s2/best.pt --steps $RSTEPS --field $F --learners 2 --seed $s
      race_score ${see}_${r}_s$s runs/fr_${see}_${r}_s$s/last.pt
    done
  done
done
unset GBRACE_BLIND
unset GBRACE_NOISE

# Question 3: the optimiser at level 1 with the eastern airspaces open, then with every airspace open.
for rules in open_east open; do
  for sp in $SPLITS; do
    step air_${sp}_$rules $PY scripts/evaluate.py --split $sp --method mpc --spread 2 --noise 1 --rules $rules --tag f_mpc_x1
  done
done

# Question 1 at the other levels of uncertainty.
for n in 0 2 3 4; do
  optimiser $n
  solo $n
done

$PY scripts/final_report.py > runs/final/report.md 2>&1
echo done > runs/final/all.done
