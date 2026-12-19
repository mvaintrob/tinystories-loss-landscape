#!/bin/bash
# NOTEBOOK 15.80, part C: corrected-curvature refits (regdense_xc.py, plain MSE only), queued behind q_entk_master2.sh, then scored. Nothing here kills or deletes.
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; LOG=$W/joint.log; N=65498; V=mse; cd $W/code
until grep -q 'DONE q entk master2' $LOG; do sleep 60; done
say() { echo "$1 15.80 xc $V n$N b$B g$GA $2 $(date -u +%d-%H:%M)UTC" >> $LOG; }
score() { [ -s $L/$1/gauss_gvi.pt ] || { say SKIP "score $1 (no file)"; return; }
  grep -q QSLICES_DONE $O/$1.log 2>/dev/null || $PY -u q_slices.py --out $O/$1 --src $L --q $L/$1/gauss_gvi.pt --loss $V --n $N --beta $B --gamma $GA --do score > $O/$1.log 2>&1 < /dev/null
  grep -q QSLICES_DONE $O/$1.log && say DONE "score $1" || say FAIL "score $1"; }
run() { B=$1; GA=$2; L=$W/kl/q${V}_WA_n${N}_b${B}_g${GA}; O=$W/slices/q${V}_n${N}_b${B}_g${GA}; mkdir -p $L/xc_fit $L/xc_avg $L/xc_best $O
  export CUDA_VISIBLE_DEVICES=0 TS_GAMMA=$GA TS_BETA=$B TS_PREP=$W/data/prepared_big.pt TS_LOSS=lnq TS_ROOT=$L TS_CODE=$W/code_mf TS_RECENTER=$W/kl/qfields_n$N/$V.pt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; unset TS_OFF TS_QKL TS_FIXA TS_FIXW TS_C
  say LAUNCH "(start: entk_fit)"
  grep -q REGDENSE_DONE $L/xc_fit/fit.log 2>/dev/null || $PY -u regdense_xc.py --out $L/xc_fit --init $L/entk_fit/gauss_gvi.pt --gamma $GA --beta $B --n $N --iters 16 --K 32 --hess 8 --eta 0.35 --efloor 1.0 --always_clamp 1 --clip 400 --avg_from 5 > $L/xc_fit/fit.log 2>&1 < /dev/null
  grep -q REGDENSE_DONE $L/xc_fit/fit.log && say DONE fit || { say FAIL fit; return; }
  [ -s $L/xc_fit/gauss_avg.pt ] && ln -sf $L/xc_fit/gauss_avg.pt $L/xc_avg/gauss_gvi.pt; [ -s $L/xc_fit/gauss_best.pt ] && ln -sf $L/xc_fit/gauss_best.pt $L/xc_best/gauss_gvi.pt
  score xc_fit; score xc_avg; score xc_best; say DONE all; }
run 30000 1000
run 3000 1000
run 30000 10000
run 3000 100
echo "DONE 15.80 xc master $(date -u +%d-%H:%M)UTC" >> $LOG
