#!/bin/bash
# NOTEBOOK 15.91: optimized full-covariance Gaussian on (W, A), plain MSE, 65,498 contexts. Nothing here kills or deletes.
# Usage: q_fullgauss.sh <gpu> <beta> <gamma> [iters = 20] [extra args for q_fullgauss.py]
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; LOG=$W/joint.log; GPU=$1; B=$2; GA=$3; IT=${4:-20}; shift 4 2>/dev/null; N=65498; C=$W/code
L=$W/kl/qmse_WA_n${N}_b${B}_g${GA}; O=$W/kl/qmse_WA_n${N}_b${B}_g${GA}_s2/fullgauss; mkdir -p $O
export CUDA_VISIBLE_DEVICES=$GPU TS_GAMMA=$GA TS_BETA=$B TS_PREP=$W/data/prepared_big.pt TS_LOSS=lnq TS_ROOT=${L}_s2 TS_CODE=$W/code_mf TS_RECENTER=$W/kl/qfields_n65498/mse.pt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; unset TS_OFF TS_QKL TS_FIXA TS_FIXW TS_C
say() { echo "$1 15.91 fullgauss mse n$N b$B g$GA $2 $(date -u +%d-%H:%M)UTC" >> $LOG; }; say LAUNCH "(gpu $GPU, iters $IT)"
SRC="--src ${L}_s2"; [ -f $L/ref/samples.pt ] && SRC="$SRC --src $L"
FR=$W/slices/qmse_n${N}_b${B}_g${GA}_s2/xc_avg.json; [ -s $FR ] && FR="--fref $FR" || FR=""
[ -s ${L}_s2/xc_fit/gauss_avg.pt ] && [ -f ${L}_s2/ref/samples.pt ] || { say "FAIL no fit or chains"; exit 1; }
cd $C; $PY -u q_fullgauss.py --out $O --init ${L}_s2/xc_fit/gauss_avg.pt $SRC $FR --n $N --beta $B --gamma $GA --iters $IT "$@" > $O/fit.log 2>&1 < /dev/null
grep -q QFULL_DONE $O/fit.log && say DONE all || say FAIL fit
