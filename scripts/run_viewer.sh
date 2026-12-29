#!/bin/sh
# Replays the flights and races shown in the viewer, then builds docs/viewer/index.html.
PY=./.venv/Scripts/python
export GBRACE_VIEW=short
mkdir -p runs/logs runs/viewer
unset GBRACE_BLIND
GBRACE_NOISE=1 $PY scripts/export_viewer.py race > runs/logs/viewer_race_see.log 2>&1
GBRACE_NOISE=1 GBRACE_BLIND=1 $PY scripts/export_viewer.py race > runs/logs/viewer_race_blind.log 2>&1
$PY scripts/export_viewer.py solo > runs/logs/viewer_solo.log 2>&1
[ -f scripts/build_viewer.py ] && $PY scripts/build_viewer.py > runs/logs/viewer_build.log 2>&1
echo "$(date '+%m-%d %H:%M') viewer export done" >> runs/logs/standing_progress.log
