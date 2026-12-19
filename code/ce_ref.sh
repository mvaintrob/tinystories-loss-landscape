#!/bin/bash
# True-CE joint (W, A) reference chains only (no annealing). Usage: ce_ref.sh <n> <beta> <gamma> [warmup] [steps]
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; N=$1; B=$2; GA=$3; L=$W/kl/ce_WA_n${N}_b${B}_g$GA; mkdir -p $L
export TS_GAMMA=$GA TS_BETA=$B TS_PREP=${PREP:-$W/data/prepared_big.pt} TS_ROOT=$L TS_CODE=${MFCODE:-$W/code_mf} TS_LOSS=ce; unset TS_OFF TS_QKL TS_FIXA TS_FIXW
cd $TS_CODE; [ -f $L/ref/samples.pt ] || $PY -u mf.py ref --gamma $GA --beta $B --n $N --tag ref --chains 8 --warmup ${4:-1200} --steps ${5:-1600} --thin 10 --seed 601 > $L/ref.log 2>&1 && echo DONE ce_ref n$N b$B g$GA $(date +%d-%H:%M) >> $W/joint.log || echo FAIL ce_ref n$N b$B g$GA >> $W/joint.log
