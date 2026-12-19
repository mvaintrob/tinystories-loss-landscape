#!/bin/bash
# NOTEBOOK 15.81: recentred single Gaussian on the hero cell (65,498 contexts, beta 30,000, gamma 1e4, true CE). H100 box, shares the GPU with the 15.80 refits.
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; LOG=$W/joint.log; N=65498; B=30000; GA=10000; export CUDA_VISIBLE_DEVICES=0
Q=$W/kl/ce_WA_n${N}_b${B}_g$GA/cedense_vg2/gauss_gvi.pt; SG=$W/sg/n${N}_b${B}_g$GA/B4096_h0.00035_s21; T=$W/kl/lnq_WA_n${N}_b${B}_g$GA; SL=$W/slices/n${N}_b${B}_g$GA
mkdir -p $T $SL; stamp() { date -u +%d-%H:%MUTC; }; cd $W/code; unset TS_OFF TS_QKL TS_FIXA TS_FIXW TS_RECENTER TS_C
export TS_GAMMA=$GA TS_BETA=$B TS_PREP=$W/data/prepared_big.pt TS_CODE=$W/code_mf TS_LOSS=lnq TS_ROOT=$T PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "LAUNCH 15.81 hero_recentre2 n$N b$B g$GA $* $(stamp)" >> $LOG
$PY -u hero_recentre2.py --out $SL/hero_recentre2.json --ce $SG --q $Q --n $N --beta $B --gamma $GA "$@" > $SL/hero_recentre2.log 2>&1 < /dev/null && echo "DONE 15.81 hero_recentre2 n$N b$B $(stamp)" >> $LOG || echo "FAIL 15.81 hero_recentre2 n$N b$B $(stamp)" >> $LOG
