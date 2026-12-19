#!/bin/bash
# NOTEBOOK 15.83: plain-MSE crescent planes for one cell. Usage: q_crescent_run.sh <beta> <gamma> <tag> <fit names, comma separated> [extra args for q_crescent.py]
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; LOG=$W/joint.log; V=mse; N=65498; B=$1; GA=$2; TAG=$3; FITS=$4; shift 4
L=$W/kl/q${V}_WA_n${N}_b${B}_g${GA}; O=$W/slices/q${V}_n${N}_b${B}_g${GA}; mkdir -p $O
export CUDA_VISIBLE_DEVICES=0 TS_GAMMA=$GA TS_BETA=$B TS_PREP=$W/data/prepared_big.pt TS_LOSS=lnq TS_ROOT=$L TS_CODE=$W/code_mf TS_RECENTER=$W/kl/qfields_n$N/$V.pt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; unset TS_OFF TS_QKL TS_FIXA TS_FIXW TS_C
QA=""; for f in $(echo $FITS | tr ',' ' '); do QA="$QA --q $f=$L/$f/gauss_gvi.pt"; done
echo "LAUNCH 15.83 crescent $TAG $V n$N b$B g$GA fits $FITS $* $(date -u +%d-%H:%M)UTC" >> $LOG; cd $W/code
$PY -u q_crescent.py --out $O/$TAG --src $L --n $N --beta $B --gamma $GA $QA "$@" > $O/$TAG.log 2>&1 < /dev/null
grep -q QCRESCENT_DONE $O/$TAG.log && echo "DONE 15.83 crescent $TAG $V n$N b$B g$GA $(date -u +%d-%H:%M)UTC" >> $LOG || echo "FAIL 15.83 crescent $TAG $V n$N b$B g$GA $(date -u +%d-%H:%M)UTC" >> $LOG
