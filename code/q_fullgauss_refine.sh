#!/bin/bash
# NOTEBOOK 15.91: continue the full-Gaussian fit from a stored Gaussian with more Hessian draws per iteration (independent random stream). Nothing here kills or deletes.
# Usage: q_fullgauss_refine.sh <gpu> <beta> <gamma> <from: folder under the cell holding full_avg.pt> <to: output folder name> [iters = 12] [hess = 16] [seed = 191]
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; LOG=$W/joint.log; GPU=$1; B=$2; GA=$3; FROM=$4; TO=$5; IT=${6:-12}; HE=${7:-16}; SEED=${8:-191}; N=65498; C=$W/code
L=$W/kl/qmse_WA_n${N}_b${B}_g${GA}; O=${L}_s2/$TO; mkdir -p $O
export CUDA_VISIBLE_DEVICES=$GPU TS_GAMMA=$GA TS_BETA=$B TS_PREP=$W/data/prepared_big.pt TS_LOSS=lnq TS_ROOT=${L}_s2 TS_CODE=$W/code_mf TS_RECENTER=$W/kl/qfields_n65498/mse.pt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; unset TS_OFF TS_QKL TS_FIXA TS_FIXW TS_C
say() { echo "$1 15.91 fullgauss refine mse n$N b$B g$GA $TO $2 $(date -u +%d-%H:%M)UTC" >> $LOG; }; say LAUNCH "(gpu $GPU, from $FROM, iters $IT, hess $HE)"
SRC="--src ${L}_s2"; [ -f $L/ref/samples.pt ] && SRC="$SRC --src $L"
FR=$W/slices/qmse_n${N}_b${B}_g${GA}_s2/xc_avg.json; [ -s $FR ] && FR="--fref $FR" || FR=""
[ -s ${L}_s2/$FROM/full_avg.pt ] || { say "FAIL nothing to resume"; exit 1; }
cd $C; $PY -u q_fullgauss.py --out $O --resume ${L}_s2/$FROM/full_avg.pt $SRC $FR --n $N --beta $B --gamma $GA --iters $IT --hess $HE --K 32 --avg_from 3 --score_every 0 --skip_checks 1 --seed $SEED > $O/fit.log 2>&1 < /dev/null
grep -q QFULL_DONE $O/fit.log && say DONE all || say FAIL fit
