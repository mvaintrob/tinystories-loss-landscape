#!/bin/bash
# Fit the W Gaussian to true CE (start: the twin's dense fit), then score it with the CE-native conditional once the CE truth exists.
# Usage: cefit_cell.sh <n> <beta> <gamma> <twin truth dir under kl/> <run dir under runs/> [iters] [K]
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; N=$1; B=$2; GA=$3; T=$W/kl/$4; OUT=$W/runs/$5; L=$W/kl/ce_WA_n${N}_b${B}_g$GA; mkdir -p $L/cedense $OUT
export TS_GAMMA=$GA TS_BETA=$B TS_PREP=${PREP:-$W/data/prepared_big.pt} TS_LOSS=lnq TS_ROOT=$T TS_CODE=${MFCODE:-$W/code_mf}; unset TS_OFF TS_QKL TS_FIXA TS_FIXW
while [ ! -f $T/regdense/gauss_gvi.pt ]; do sleep 30; done
cd $W/code; G="--n $N --beta $B --gamma $GA"
grep -q CEDENSE_DONE $L/cedense/fit.log 2>/dev/null || $PY -u cedense.py --out $L/cedense --init $T/regdense/gauss_gvi.pt $G --iters ${6:-10} --K ${7:-24} > $L/cedense/fit.log 2>&1 || { echo FAIL cedense $L >> $W/joint.log; exit 1; }
echo DONE cedense n$N b$B g$GA $(date +%d-%H:%M) >> $W/joint.log
while [ ! -f $L/temper_rev/result.json ] || [ ! -f $L/temper_fwd/result.json ]; do sleep 30; done
$PY -u cecond.py --out $OUT/cecond_fit.json --ce $L $G --K 48 --fwd 64 --q twin_dense=$T/regdense/gauss_gvi.pt --q ce_dense=$L/cedense/gauss_gvi.pt > $OUT/cecond_fit.log 2>&1 && echo DONE cecond_fit n$N b$B g$GA $(date +%d-%H:%M) >> $W/joint.log || echo FAIL cecond_fit n$N b$B g$GA >> $W/joint.log
