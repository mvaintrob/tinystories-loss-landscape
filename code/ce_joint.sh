#!/bin/bash
# True-CE joint (W, A) truth for a cell, then score the twin-built closed-form Ansatz (dense q(W) x regression conditional) against it.
# Usage: ce_joint.sh <n> <beta> <gamma> <twin truth dir under kl/ holding regdense/ and regfit_block/> <run dir under runs/>
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; N=$1; B=$2; GA=$3; T=$W/kl/$4; OUT=$W/runs/$5; L=$W/kl/ce_WA_n${N}_b${B}_g$GA; mkdir -p $L $OUT
export TS_GAMMA=$GA TS_BETA=$B TS_PREP=${PREP:-$W/data/prepared_big.pt} TS_ROOT=$L TS_CODE=${MFCODE:-$W/code_mf}; unset TS_OFF TS_QKL TS_FIXA TS_FIXW
G="--gamma $GA --beta $B --n $N"; Q="--q block=$T/regfit_block/gauss_gvi.pt --q dense=$T/regdense/gauss_gvi.pt"
while [ ! -f $T/regdense/gauss_gvi.pt ]; do sleep 30; done
cd $W/code; TS_LOSS=lnq $PY -u ce_score.py $Q --out $OUT/ce_score_q.json --n $N --beta $B --gamma $GA > $OUT/ce_score_q.log 2>&1
cd $TS_CODE; export TS_LOSS=ce
[ -f $L/ref/samples.pt ] || $PY -u mf.py ref $G --tag ref --chains 8 --warmup 1200 --steps 1600 --thin 10 --seed 601 > $L/ref.log 2>&1 || { echo FAIL ce ref $L >> $W/joint.log; exit 1; }
[ -f $L/temper_fwd/result.json ] || $PY -u temper.py $G --direction forward --tag temper_fwd --c 0.03 --chains 16 > $L/temper_fwd.log 2>&1 || echo FAIL ce fwd $L >> $W/joint.log
[ -f $L/temper_rev/result.json ] || $PY -u temper.py $G --direction reverse --tag temper_rev --c 0.03 --chains 16 > $L/temper_rev.log 2>&1 || echo FAIL ce rev $L >> $W/joint.log
cd $W/code; TS_LOSS=lnq $PY -u ce_score.py $Q --ce $L --out $OUT/ce_score.json --n $N --beta $B --gamma $GA > $OUT/ce_score.log 2>&1 && echo DONE ce_joint n$N b$B g$GA $(date +%d-%H:%M) >> $W/joint.log || echo FAIL ce_score $L >> $W/joint.log
