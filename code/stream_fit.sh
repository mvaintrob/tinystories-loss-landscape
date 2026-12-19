#!/bin/bash
# Streaming ("minibatch over contexts") CE fit of the W Gaussian on the pool: one damped Newton step of cedense.py per call, each call on a
# FRESH block of n contexts (TS_OFF = block * n), started from the previous call's final iterate. Step sizes 0.5 for the first BURN calls,
# then 1/2, 1/3, 1/4, ... (running average of the per-block Newton targets), so after K calls the Gaussian has seen about (K - BURN + 1) * n
# contexts at the cost of K single-block iterations. Block 0 is never used by the fit (it is the block the score conditions on).
# Usage: [PREP=pool] [MFCODE=..] stream_fit.sh <n> <beta> <gamma> <init gauss .pt> <calls K> [burn=4] [first block=1] [tag=stream]
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; LOG=$W/joint.log; N=$1; B=$2; GA=$3; INIT=$4; K=$5; BURN=${6:-4}; B1=${7:-1}; TAG=${8:-stream}
O=$W/kl/ce_WA_${TAG}${N}_b${B}_g$GA; T=$W/kl/lnq_WA_${TAG}${N}_b${B}_g$GA; mkdir -p $O $T
export TS_GAMMA=$GA TS_BETA=$B TS_PREP=${PREP:-$W/data/prepared_pool.pt} TS_CODE=${MFCODE:-$W/code_mf} TS_LOSS=lnq TS_ROOT=$T; unset TS_QKL TS_FIXA TS_FIXW
cd $W/code; CUR=$INIT
for k in $(seq 1 $K); do
  D=$O/call$k; mkdir -p $D
  if [ $k -le $BURN ]; then ETA=0.5; else ETA=$($PY -c "print(1.0 / ($k - $BURN + 2))"); fi
  if ! grep -q CEDENSE_DONE $D/fit.log 2>/dev/null; then
    TS_OFF=$(( (B1 + k - 1) * N )) $PY -u cedense.py --out $D --init $CUR --n $N --beta $B --gamma $GA --iters 1 --K 16 --vg 6 --nxi 8 --eta $ETA --clip 500 --seed $((81 + k)) --savelast 1 > $D/fit.log 2>&1 \
      || { echo "FAIL stream_fit $TAG n$N b$B call $k" >> $LOG; exit 1; }
  fi
  if [ -f $D/gauss_last.pt ]; then CUR=$D/gauss_last.pt; else CUR=$D/gauss_gvi.pt; echo "NOTE stream_fit $TAG call $k: step rejected, kept the block's starting iterate" >> $LOG; fi
  ln -sfn $CUR $O/gauss_stream.pt
  echo "DONE stream_fit $TAG n$N b$B call $k/$K eta $ETA $(date +%d-%H:%M)" >> $LOG
done
