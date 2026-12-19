#!/bin/bash
# NOTEBOOK 15.88: per-neuron-block versions of a fitted dense Gaussian on W, and their scores against the same chains. Nothing here kills or deletes.
# Usage: q_bd.sh <gpu> <beta> <gamma> <suffix, e.g. _s2 or "">
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; LOG=$W/joint.log; V=mse; N=65498; GPU=$1; B=$2; GA=$3; SF=$4; C=$W/code
L=$W/kl/q${V}_WA_n${N}_b${B}_g${GA}$SF; O=$W/slices/q${V}_n${N}_b${B}_g${GA}$SF; mkdir -p $L/bd $O
export CUDA_VISIBLE_DEVICES=$GPU TS_GAMMA=$GA TS_BETA=$B TS_PREP=$W/data/prepared_big.pt TS_LOSS=lnq TS_ROOT=$L TS_CODE=$W/code_mf TS_RECENTER=$W/kl/qfields_n$N/$V.pt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; unset TS_OFF TS_QKL TS_FIXA TS_FIXW TS_C
say() { echo "$1 15.88 blockdiag $V n$N b$B g$GA$SF $2 $(date -u +%d-%H:%M)UTC" >> $LOG; }; say LAUNCH "(gpu $GPU)"; cd $C
grep -q QBLOCKDIAG_DONE $L/bd/blockdiag.log 2>/dev/null || $PY -u q_blockdiag.py $L/xc_fit/gauss_avg.pt $L/bd > $L/bd/blockdiag.log 2>&1 < /dev/null
grep -q QBLOCKDIAG_DONE $L/bd/blockdiag.log && say DONE split || { say FAIL split; exit 1; }
for k in prec marg; do
  grep -q QSLICES_DONE $O/bd_$k.log 2>/dev/null || $PY -u q_slices.py --out $O/bd_$k --src $L --q $L/bd/gauss_$k.pt --loss $V --n $N --beta $B --gamma $GA --do score --seed 31 > $O/bd_$k.log 2>&1 < /dev/null
  grep -q QSLICES_DONE $O/bd_$k.log && say DONE "score $k" || say FAIL "score $k"; done
say DONE all
