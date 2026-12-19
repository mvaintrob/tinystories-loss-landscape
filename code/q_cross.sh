#!/bin/bash
# NOTEBOOK 15.84, cross scores: one W Gaussian scored against one set of chains. Nothing here kills or deletes.
# Usage: q_cross.sh <gpu> <beta> <gamma> <out name> <cell dir with ref/samples.pt> <gauss file>
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; LOG=$W/joint.log; V=mse; N=65498; GPU=$1; B=$2; GA=$3; NAME=$4; SRC=$5; Q=$6
O=$W/slices/q${V}_n${N}_b${B}_g${GA}_s2; mkdir -p $O; cd $W/code
export CUDA_VISIBLE_DEVICES=$GPU TS_GAMMA=$GA TS_BETA=$B TS_PREP=$W/data/prepared_big.pt TS_LOSS=lnq TS_ROOT=$SRC TS_CODE=$W/code_mf TS_RECENTER=$W/kl/qfields_n$N/$V.pt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; unset TS_OFF TS_QKL TS_FIXA TS_FIXW TS_C
say() { echo "$1 15.84 cross $V n$N b$B g$GA $NAME $(date -u +%d-%H:%M)UTC" >> $LOG; }
[ -s $Q ] && [ -f $SRC/ref/samples.pt ] || { say "SKIP (no file)"; exit 1; }
say LAUNCH; $PY -u q_slices.py --out $O/$NAME --src $SRC --q $Q --loss $V --n $N --beta $B --gamma $GA --do score --seed 31 > $O/$NAME.log 2>&1 < /dev/null
grep -q QSLICES_DONE $O/$NAME.log && say DONE || say FAIL
