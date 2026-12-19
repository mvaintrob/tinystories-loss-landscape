#!/bin/bash
# NOTEBOOK 15.90, step 2: the second run's pipeline (q_rep2.sh: chains, exact-curvature fit from the prior, scores) for one plain-MSE cell on a subset of the contexts,
# then the finite-data numbers with the other contexts as held-out. Same loss function for every n (fields file of the 65,498 contexts). Nothing here kills or deletes.
# Usage: q_nrun.sh <gpu> <beta> <gamma> <n> <tag> [first row of the subset = 0] [fit iterations = 24]
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; LOG=$W/joint.log; V=mse; GPU=$1; B=$2; GA=$3; N=$4; TAG=$5; LO=${6:-0}; IT=${7:-24}; C=$W/code
L=$W/kl/q${V}_WA_n${N}_b${B}_g${GA}_$TAG; O=$W/slices/q${V}_n${N}_b${B}_g${GA}_$TAG; mkdir -p $L/xc_fit $L/xc_avg $O
PREP=$W/data/prepared_big.pt; [ "$LO" != 0 ] && PREP=$W/data/prepared_big_from$LO.pt
export CUDA_VISIBLE_DEVICES=$GPU TS_GAMMA=$GA TS_BETA=$B TS_PREP=$PREP TS_LOSS=lnq TS_ROOT=$L TS_CODE=$W/code_mf TS_RECENTER=$W/kl/qfields_n65498/$V.pt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; unset TS_OFF TS_QKL TS_FIXA TS_FIXW TS_C
G="--gamma $GA --beta $B --n $N"; say() { echo "$1 15.90 nrun $V n$N b$B g$GA $TAG $2 $(date -u +%d-%H:%M)UTC" >> $LOG; }; say LAUNCH "(gpu $GPU, rows from $LO, fit iters $IT)"
[ -s $TS_RECENTER ] && [ -s $PREP ] || { say "FAIL no fields or data file"; exit 1; }
[ -f $W/kl/init_prior.pt ] || { say "FAIL no init_prior.pt"; exit 1; }
( cd $TS_CODE; [ -f $L/ref/samples.pt ] || $PY -u mf.py ref $G --tag ref --chains 8 --warmup 1200 --steps 1600 --thin 10 --seed 603 > $L/ref.log 2>&1 < /dev/null
  [ -f $L/ref/samples.pt ] && say DONE ref || say FAIL ref
  cd $C; [ -f $L/ref/samples.pt ] && CUDA_VISIBLE_DEVICES= $PY q_rhat.py $L > $O/rhat.log 2>&1; say DONE rhat ) &
cd $C
grep -q REGDENSE_DONE $L/xc_fit/fit.log 2>/dev/null || $PY -u regdense_xc.py --out $L/xc_fit --init $W/kl/init_prior.pt $G --iters $IT --K 32 --hess 8 --eta 0.35 --efloor 1.0 --always_clamp 1 --clip 400 --avg_from $((IT - 11)) --seed 61 > $L/xc_fit/fit.log 2>&1 < /dev/null
grep -q REGDENSE_DONE $L/xc_fit/fit.log && say DONE fit || { say FAIL fit; wait; exit 1; }
[ -s $L/xc_fit/gauss_avg.pt ] && ln -sf $L/xc_fit/gauss_avg.pt $L/xc_avg/gauss_gvi.pt; wait
[ -f $L/ref/samples.pt ] || { say "FAIL no chains, stopping before scores"; exit 1; }
grep -q QSLICES_DONE $O/xc_avg.log 2>/dev/null || $PY -u q_slices.py --out $O/xc_avg --src $L --q $L/xc_avg/gauss_gvi.pt --loss $V --n $N --beta $B --gamma $GA --do score --seed 31 > $O/xc_avg.log 2>&1 < /dev/null
grep -q QSLICES_DONE $O/xc_avg.log && say DONE "score" || say FAIL "score"
$PY -u q_fd.py --out $O/fd --src $L --q $L/xc_fit/gauss_avg.pt --n $N --beta $B --gamma $GA --K 256 --eval_prep $W/data/prepared_big.pt --train_lo $LO > $O/fd.log 2>&1 < /dev/null
grep -q QFD_DONE $O/fd.log && say DONE fd || say FAIL fd
say DONE all
