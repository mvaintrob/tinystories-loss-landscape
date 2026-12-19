#!/bin/bash
# Ansatz of the n-context cell scored against an arbitrary sample set (HMC chains of the cell, or minibatch samples of the pool posterior):
# cecond.py with --dump, then jq.py (J against p_n and against p_pool, no free energy).
# Usage: [PREP=..] [MFCODE=..] [KQ=16] [NXI=16] [NOPRIOR=1] qpool.sh <n> <beta> <gamma> <W gauss .pt> <dir with ref/samples.pt> <tag>
W=/workspace/ts_wgauss_20261210; N=$1; B0=$2; GA=$3; Q=$4; SRC=$5; TAG=$6; T=$W/kl/lnq_WA_n${N}_b${B0}_g$GA; O=$W/sg/n${N}_b${B0}_g${GA}/qpool_$TAG; mkdir -p $O
PN=${PREP:-$W/data/prepared_big.pt}; export TS_GAMMA=$GA TS_BETA=$B0 TS_PREP=$PN TS_ROOT=$T TS_CODE=${MFCODE:-$W/code_mf}; unset TS_OFF TS_QKL TS_FIXA TS_FIXW
[ -n "$NOPRIOR" ] && export CECOND_NOPRIOR=1
cd $W/code
grep -q CECOND_DONE $O/cecond.log 2>/dev/null || TS_LOSS=lnq /venv/main/bin/python -u cecond.py --out $O/cecond.json --ce $SRC --n $N --beta $B0 --gamma $GA --K ${KQ:-16} --fwd 48 --vg 8 --nxi ${NXI:-16} --q ce=$Q --dump $O/dump.pt > $O/cecond.log 2>&1 || { echo FAIL qpool cecond n$N $TAG >> $W/joint.log; exit 1; }
TS_LOSS=ce TS_PREP=$W/data/prepared_pool.pt /venv/main/bin/python -u jq.py --dump $O/dump.pt --out $O/jq.json --n $N --npool ${NPOOL:-2019726} --beta $B0 --gamma $GA --prep-n $PN --prep-pool $W/data/prepared_pool.pt > $O/jq.log 2>&1 \
  && echo DONE qpool n$N b$B0 $TAG $(date +%d-%H:%M) >> $W/joint.log || echo FAIL qpool jq n$N $TAG >> $W/joint.log
