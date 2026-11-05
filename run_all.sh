#!/bin/bash
# Full-scale run: 1000 trajectories per system, paper's T and dt grid.
cd "$(dirname "$0")"
PY=/opt/anaconda3/bin/python
for s in vdp double_well lorenz; do
  $PY run_full.py --system $s --n-traj 1000 --tag full --workers 10 >> results/full_stdout.log 2>&1 || echo "FAILED $s" >> results/run.log
done
echo "ALL_DONE" >> results/run.log
