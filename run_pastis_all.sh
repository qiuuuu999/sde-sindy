#!/bin/bash
# Oct 19 PASTIS run: every stage, in order, in one background job.  DW and VdP first (complete outputs + notebook),
# then Lorenz (5-trajectory timing -> ETA -> all 1000 -> fit), then all outputs again.
#   caffeinate -i nohup ./run_pastis_all.sh > results/pastis_stdout.log 2>&1 &
# Every stage is resumable (run_sums.py skips trajectories already saved).
# Tiny end-to-end test:  TAG=pastis_test NTRAJ=6 NRES=3 W=6 TDW=400 TVDP=100 TLOR=100 ./run_pastis_all.sh
cd "$(dirname "$0")"
PY=.venv-miosr/bin/python
TAG=${TAG:-pastis}
NTRAJ=${NTRAJ:-1000}
NRES=${NRES:-100}
W=${W:-10}
if [ "$TAG" = pastis ]; then LOG=results/pastis_run.log; OUT=results/pastis_stdout.log
else LOG=results/${TAG}_run.log; OUT=results/${TAG}_stdout.log; fi
targ() { [ -n "$1" ] && echo "--T $1"; }      # optional shorter trajectories (tests only)
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
stage() {   # stage <name> <command...>
  local name=$1; shift
  local t0=$(date +%s)
  log "STAGE START $name"
  "$@" >> $OUT 2>&1
  local rc=$?
  log "STAGE END $name rc=$rc wall=$(( ($(date +%s) - t0) / 60 )) min"
  return $rc
}
outputs() {  # tables, figures, theory, notebook for the given systems
  stage "tables $*" $PY make_tables_pastis.py --tag $TAG --systems "$@"
  stage "plots $*" $PY plot_pastis.py --tag $TAG --systems "$@"
  stage "theory $*" $PY theory_bias.py --tag $TAG --systems "$@"
  stage "notebook" $PY make_notebook_04.py --tag $TAG
  log "outputs written for: $*"
}

log "RUN START run_pastis_all.sh (tag $TAG). Plan: DW sums ~1 h, VdP sums ~1.5 h, DW fits ~0.2 h, VdP fits ~5 h, outputs; then Lorenz (timing of 5 traj, ETA logged below)."

# ---- double well and Van der Pol ----
for s in double_well vdp; do
  if [ $s = double_well ]; then TT=$(targ $TDW); else TT=$(targ $TVDP); fi
  stage "sums $s" $PY run_sums.py --system $s --n-traj $NTRAJ $TT --tag $TAG --drift-select pastis \
        --kmax 12 --workers $W --log $LOG || { log "FAILED sums $s"; exit 1; }
done
for s in double_well vdp; do
  stage "fit $s" $PY fit_pastis_sums.py --system $s --tag $TAG --n-resamples $NRES --stop full \
        --workers $W --log $LOG || { log "FAILED fit $s"; exit 1; }
done
outputs double_well vdp

# ---- Lorenz: time 5 trajectories, log the ETA, then all ----
t0=$(date +%s)
stage "sums lorenz (5-trajectory timing)" $PY run_sums.py --system lorenz --n-traj 5 $(targ $TLOR) --tag $TAG \
      --drift-select pastis --kmax 12 --workers $W --log $LOG || { log "FAILED sums lorenz (5)"; exit 1; }
t5=$(( $(date +%s) - t0 ))
# 5 trajectories ran in parallel; 995 more on $W workers, assume 1.3x slower with all cores busy
eta=$(( t5 * (NTRAJ - 5) * 13 / (W * 10) / 60 ))
log "ETA total lorenz sums: 5 traj took ${t5} s in parallel -> ~${eta} min for the other $((NTRAJ - 5)) (then ~2-6 h of fits)"
stage "sums lorenz" $PY run_sums.py --system lorenz --n-traj $NTRAJ $(targ $TLOR) --tag $TAG --drift-select pastis \
      --kmax 12 --workers $W --log $LOG || { log "FAILED sums lorenz"; exit 1; }
stage "fit lorenz" $PY fit_pastis_sums.py --system lorenz --tag $TAG --n-resamples $NRES --stop ic \
      --workers $W --log $LOG || { log "FAILED fit lorenz"; exit 1; }
outputs double_well vdp lorenz

log "ALL_DONE"
