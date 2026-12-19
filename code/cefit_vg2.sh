#!/bin/bash
# CE fit of the W Gaussian with the self-consistent Gaussian readout conditional (for which grad S = E_b U_W is exact for the Ansatz's own
# objective, by stationarity of the conditional's centre and precision), then the matched score with the same conditional.
# Usage: cefit_vg.sh <n> <beta> <gamma> <twin dir under kl/> <run dir under runs/> [iters] [K] [vg] [nxi]
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; N=$1; B=$2; GA=$3; T=$W/kl/$4; OUT=$W/runs/$5; L=$W/kl/ce_WA_n${N}_b${B}_g$GA; D=${DTAG:-cedense_vg}; mkdir -p $L/$D $OUT
export TS_GAMMA=$GA TS_BETA=$B TS_PREP=${PREP:-$W/data/prepared_big.pt} TS_LOSS=lnq TS_ROOT=$T TS_CODE=${MFCODE:-$W/code_mf}; unset TS_OFF TS_QKL TS_FIXA TS_FIXW
cd $W/code; G="--n $N --beta $B --gamma $GA"; VG="--vg ${8:-6} --nxi ${9:-8}"
grep -q CEDENSE_DONE $L/$D/fit.log 2>/dev/null || $PY -u cedense.py --out $L/$D ${FITARGS:-} --init $T/regdense/gauss_gvi.pt $G --iters ${6:-6} --K ${7:-16} $VG > $L/$D/fit.log 2>&1 || { echo FAIL cedense_vg $L >> $W/joint.log; exit 1; }
while [ ! -f $L/ref/samples.pt ]; do sleep 30; done
$PY -u cecond.py --out $OUT/cecond_${DTAG:-vgfit}.json --ce $L $G --K 32 --fwd 48 --vg 8 --nxi 16 --q twin_dense=$T/regdense/gauss_gvi.pt --q ce_dense_vg=$L/$D/gauss_gvi.pt > $OUT/cecond_${DTAG:-vgfit}.log 2>&1 && echo DONE cefit_vg n$N b$B g$GA $(date +%d-%H:%M) >> $W/joint.log || echo FAIL cefit_vg-score n$N b$B g$GA >> $W/joint.log
