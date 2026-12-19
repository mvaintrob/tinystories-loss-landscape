#!/bin/bash
# Exact posterior against the Ansatz on planes and at samples (ansatz_slices.py, NOTEBOOK 15.54). One GPU, jobs in sequence.
# Usage: slices_run.sh <gpu> "<n> <beta> <gamma> <fit dir under kl/ce_WA_..> <tag> <extra args with ; for spaces>" ...   Outputs slices/n<n>_b<beta>_g<gamma>/<tag>.{json,log}
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; GPU=$1; shift
for job in "$@"; do set -- $job; N=$1; B=$2; GA=$3; FIT=$4; TAG=$5; X=$(echo "$6" | tr ';' ' ')
  T=$W/kl/lnq_WA_n${N}_b${B}_g$GA; L=$W/kl/ce_WA_n${N}_b${B}_g$GA; O=$W/slices/n${N}_b${B}_g$GA; mkdir -p $O
  grep -q SLICES_DONE $O/$TAG.log 2>/dev/null && continue
  export CUDA_VISIBLE_DEVICES=$GPU TS_GAMMA=$GA TS_BETA=$B TS_PREP=$W/data/prepared_big.pt TS_LOSS=lnq TS_ROOT=$T TS_CODE=$W/code_mf; unset TS_OFF TS_QKL TS_FIXA TS_FIXW
  cd $W/code; echo "LAUNCH slices n$N b$B g$GA $TAG (gpu $GPU) $(date -u +%d-%H:%M)UTC" >> $W/joint.log
  $PY -u ansatz_slices.py --out $O/$TAG.json --ce $L --n $N --beta $B --gamma $GA --q $L/$FIT/gauss_gvi.pt $X > $O/$TAG.log 2>&1 \
    && echo "DONE slices n$N b$B g$GA $TAG $(date -u +%d-%H:%M)UTC" >> $W/joint.log || echo "FAIL slices n$N b$B g$GA $TAG $(date -u +%d-%H:%M)UTC" >> $W/joint.log
done
