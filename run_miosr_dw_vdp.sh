#!/bin/bash
# Full-scale MIOSR rerun for double well and Van der Pol (Lorenz not run: ~31 h, see REPORT.md).
# Stage 1: 1000 trajectories each, save block sums.  Stage 2: MIOSR/STLSQ fits on 100 resamples.
cd "$(dirname "$0")"
PY=.venv-miosr/bin/python
LOG=results/miosr_run.log
for s in double_well vdp; do
  $PY run_sums.py --system $s --n-traj 1000 --tag full --workers 10 >> results/miosr_stdout.log 2>&1 \
    || { echo "[$(date '+%F %T')] FAILED sums $s" >> $LOG; exit 1; }
done
for s in double_well vdp; do
  echo "[$(date '+%F %T')] START fit $s (100 resamples, pool 1)" >> $LOG
  $PY fit_sums.py --system $s --tag full --n-resamples 100 --workers 10 > results/miosr/full_${s}_fit_summary.txt 2>&1 \
    || { echo "[$(date '+%F %T')] FAILED fit $s" >> $LOG; exit 1; }
  echo "[$(date '+%F %T')] END fit $s: $(grep '^wall' results/miosr/full_${s}_fit_summary.txt)" >> $LOG
done
echo "[$(date '+%F %T')] ALL_DONE dw+vdp" >> $LOG
