#!/bin/bash
# NOTEBOOK 15.89: three observables for one plain-MSE cell (function of draws, information per neuron, coupling between neurons). Nothing here kills or deletes.
# Usage: q_obs.sh <gpu> <beta> <gamma> <suffix, e.g. _s2> [K = 64] [ne = 16384] [tag = obs]
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; LOG=$W/joint.log; V=mse; N=65498; GPU=$1; B=$2; GA=$3; SF=$4; K=${5:-64}; NE=${6:-16384}; TAG=${7:-obs}; C=$W/code
L=$W/kl/q${V}_WA_n${N}_b${B}_g${GA}$SF; O=$W/slices/q${V}_n${N}_b${B}_g${GA}$SF; mkdir -p $O
export CUDA_VISIBLE_DEVICES=$GPU TS_GAMMA=$GA TS_BETA=$B TS_PREP=$W/data/prepared_big.pt TS_LOSS=lnq TS_ROOT=$L TS_CODE=$W/code_mf TS_RECENTER=$W/kl/qfields_n$N/$V.pt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; unset TS_OFF TS_QKL TS_FIXA TS_FIXW TS_C
say() { echo "$1 15.89 obs $V n$N b$B g$GA$SF $2 $(date -u +%d-%H:%M)UTC" >> $LOG; }; say LAUNCH "(gpu $GPU, K $K, ne $NE, $TAG)"; cd $C
QB=""; [ -s $L/bd/gauss_prec.pt ] && QB="--qb $L/bd/gauss_prec.pt"
$PY -u q_obs.py --out $O/$TAG --src $L --q $L/xc_fit/gauss_avg.pt $QB --n $N --beta $B --gamma $GA --K $K --ne $NE > $O/$TAG.log 2>&1 < /dev/null
grep -q QOBS_DONE $O/$TAG.log && say DONE $TAG || say FAIL $TAG
