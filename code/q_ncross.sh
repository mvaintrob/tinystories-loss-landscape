#!/bin/bash
# NOTEBOOK 15.90, cross scores between samples: one W Gaussian scored against the chains of another cell (readout re-solved on that cell's contexts). Nothing here kills or deletes.
# Usage: q_ncross.sh <gpu> <beta> <gamma> <n of the chains' cell> <chains' cell dir name under kl/> <first row of its subset> <gauss file> <out prefix under slices/>
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; LOG=$W/joint.log; V=mse; GPU=$1; B=$2; GA=$3; N=$4; SRC=$W/kl/$5; LO=$6; Q=$7; OUT=$W/slices/$8; mkdir -p $(dirname $OUT); cd $W/code
PREP=$W/data/prepared_big.pt; [ "$LO" != 0 ] && PREP=$W/data/prepared_big_from$LO.pt
export CUDA_VISIBLE_DEVICES=$GPU TS_GAMMA=$GA TS_BETA=$B TS_PREP=$PREP TS_LOSS=lnq TS_ROOT=$SRC TS_CODE=$W/code_mf TS_RECENTER=$W/kl/qfields_n65498/$V.pt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; unset TS_OFF TS_QKL TS_FIXA TS_FIXW TS_C
say() { echo "$1 15.90 cross $V b$B g$GA $8 $(date -u +%d-%H:%M)UTC" >> $LOG; }
[ -s $Q ] && [ -f $SRC/ref/samples.pt ] || { say "SKIP (no file)"; exit 1; }
say LAUNCH; $PY -u q_slices.py --out $OUT --src $SRC --q $Q --loss $V --n $N --beta $B --gamma $GA --do score --seed 31 > $OUT.log 2>&1 < /dev/null
grep -q QSLICES_DONE $OUT.log && say DONE || say FAIL
