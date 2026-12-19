#!/bin/bash
# NOTEBOOK 15.90, step 1: finite-data numbers (q_fd.py) for an existing plain-MSE cell. Nothing here kills or deletes.
# Usage: q_fd.sh <gpu> <beta> <gamma> <n> <cell suffix, e.g. _s2> [train_lo = 0] [K = 256] [tag = fd]
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; LOG=$W/joint.log; V=mse; GPU=$1; B=$2; GA=$3; N=$4; SF=$5; LO=${6:-0}; K=${7:-256}; TAG=${8:-fd}; C=$W/code
L=$W/kl/q${V}_WA_n${N}_b${B}_g${GA}$SF; O=$W/slices/q${V}_n${N}_b${B}_g${GA}$SF; mkdir -p $O
PREP=$W/data/prepared_big.pt; [ "$LO" != 0 ] && PREP=$W/data/prepared_big_from$LO.pt
export CUDA_VISIBLE_DEVICES=$GPU TS_GAMMA=$GA TS_BETA=$B TS_PREP=$PREP TS_LOSS=lnq TS_ROOT=$L TS_CODE=$W/code_mf TS_RECENTER=$W/kl/qfields_n65498/$V.pt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; unset TS_OFF TS_QKL TS_FIXA TS_FIXW TS_C
say() { echo "$1 15.90 fd $V n$N b$B g$GA$SF $2 $(date -u +%d-%H:%M)UTC" >> $LOG; }; say LAUNCH "(gpu $GPU, K $K, $TAG)"; cd $C
$PY -u q_fd.py --out $O/$TAG --src $L --q $L/xc_fit/gauss_avg.pt --n $N --beta $B --gamma $GA --K $K --eval_prep $W/data/prepared_big.pt --train_lo $LO > $O/$TAG.log 2>&1 < /dev/null
grep -q QFD_DONE $O/$TAG.log && say DONE $TAG || say FAIL $TAG
