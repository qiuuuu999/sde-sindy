#!/bin/bash
# Oct 24 weak-form run: every long stage in priority order, logged, resumable
# (run_weakform.py skips (trajectory, dt) files that already exist).
#   caffeinate -i nohup ./run_weakform_all.sh > logs/weakform_stdout.log 2>&1 &
# Lorenz can be reduced with LOR_LEVELS / LOR_NRES; the extra pooled rows-only checks run last.
cd "$(dirname "$0")"
PY=.venv-miosr/bin/python
W=${W:-10}
LOG=logs/weakform_run.log
OUT=logs/weakform_stdout.log
LOR_NRES=${LOR_NRES:-100}
LOR_LEVELS=${LOR_LEVELS:-0-19}
POOL_DW=${POOL_DW:-0-999}
POOL_VDP=${POOL_VDP:-0-99}
log() { echo "[$(date '+%F %T')] $*" >> $LOG; }
stage() {   # stage <name> <command...>; failures are logged and the run goes on
  local name=$1; shift
  local t0=$(date +%s)
  log "STAGE START $name"
  "$@" >> $OUT 2>&1
  local rc=$?
  log "STAGE END $name rc=$rc wall=$(( ($(date +%s) - t0) / 60 )) min"
  [ $rc -ne 0 ] && log "FAILED $name (continuing with the next independent stage)"
  return 0
}
outputs() {
  stage "tables+figures" $PY make_weakform_outputs.py
  stage "notebook 05" $PY make_notebook_05.py
}

log "RUN START run_weakform_all.sh: DW (main, wide, paperh) -> VdP -> Lorenz (100 resamples, all dt) -> pooled rows (VdP 0-99, DW 0-999)"
stage "fit double_well main"   $PY run_weakform.py --system double_well --mode fit --variant main   --workers $W
stage "fit double_well wide"   $PY run_weakform.py --system double_well --mode fit --variant wide   --workers $W
stage "fit double_well paperh" $PY run_weakform.py --system double_well --mode fit --variant paperh --workers $W
stage "pooled double_well (fit-mode rows of the 100 resamples)" $PY weakform_checks.py pooled --system double_well --src main
stage "phase3 noise profile"   $PY weakform_noise.py
outputs
stage "fit vdp main"           $PY run_weakform.py --system vdp --mode fit --variant main --workers $W
stage "pooled vdp (fit-mode rows of the 100 resamples)" $PY weakform_checks.py pooled --system vdp --src main
outputs
stage "fit lorenz main" $PY run_weakform.py --system lorenz --mode fit --variant main \
      --n-resamples $LOR_NRES --levels $LOR_LEVELS --workers $W
stage "pooled lorenz (fit-mode rows of the resamples)" $PY weakform_checks.py pooled --system lorenz --src main
outputs
stage "rows vdp pooled"         $PY run_weakform.py --system vdp --mode rows --trajs $POOL_VDP --workers $W
stage "pooled vdp (rows mode)"  $PY weakform_checks.py pooled --system vdp --trajs $POOL_VDP --tag rows
stage "rows double_well pooled" $PY run_weakform.py --system double_well --mode rows --trajs $POOL_DW --workers $W
stage "pooled double_well (rows mode)" $PY weakform_checks.py pooled --system double_well --trajs $POOL_DW --tag rows
outputs
log "ALL_DONE"
