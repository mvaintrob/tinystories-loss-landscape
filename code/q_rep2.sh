#!/bin/bash
# NOTEBOOK 15.84: independent second run of one plain-MSE cell: new chains (seed 602), corrected fit from the prior (regdense_xc.py, seed 61), scores with new draws
# (seed 31), cross scores against the first run where its files exist, R-hat, soft-direction planes on the new chains. Nothing here kills or deletes.
# Usage: q_rep2.sh <gpu> <beta> <gamma> [fit iterations = 24] [planes: 1 | 0]
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; LOG=$W/joint.log; V=mse; N=65498; GPU=$1; B=$2; GA=$3; IT=${4:-24}; PL=${5:-1}; C=$W/code
L1=$W/kl/q${V}_WA_n${N}_b${B}_g${GA}; L=${L1}_s2; O=$W/slices/q${V}_n${N}_b${B}_g${GA}_s2; mkdir -p $L/xc_fit $L/xc_avg $O
export CUDA_VISIBLE_DEVICES=$GPU TS_GAMMA=$GA TS_BETA=$B TS_PREP=$W/data/prepared_big.pt TS_LOSS=lnq TS_ROOT=$L TS_CODE=$W/code_mf TS_RECENTER=$W/kl/qfields_n$N/$V.pt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; unset TS_OFF TS_QKL TS_FIXA TS_FIXW TS_C
G="--gamma $GA --beta $B --n $N"; say() { echo "$1 15.84 rep2 $V n$N b$B g$GA $2 $(date -u +%d-%H:%M)UTC" >> $LOG; }; say LAUNCH "(gpu $GPU, fit iters $IT)"
[ -s $TS_RECENTER ] || { say "FAIL no fields file"; exit 1; }
[ -f $W/kl/init_prior.pt ] || $PY -c "import torch; N = 16640; torch.save(dict(mu=torch.zeros(N, dtype=torch.float64), Ls=torch.eye(N, dtype=torch.float64), logdet=0.), '$W/kl/init_prior.pt')"
( cd $TS_CODE; [ -f $L/ref/samples.pt ] || $PY -u mf.py ref $G --tag ref --chains 8 --warmup 1200 --steps 1600 --thin 10 --seed 602 > $L/ref.log 2>&1 < /dev/null
  [ -f $L/ref/samples.pt ] && say DONE ref || say FAIL ref
  cd $C; [ -f $L/ref/samples.pt ] && CUDA_VISIBLE_DEVICES= $PY q_rhat.py $L $([ -f $L1/ref/samples.pt ] && echo $L1) > $O/rhat.log 2>&1; say DONE rhat ) &
cd $C
grep -q REGDENSE_DONE $L/xc_fit/fit.log 2>/dev/null || $PY -u regdense_xc.py --out $L/xc_fit --init $W/kl/init_prior.pt $G --iters $IT --K 32 --hess 8 --eta 0.35 --efloor 1.0 --always_clamp 1 --clip 400 --avg_from $((IT - 11)) --seed 61 > $L/xc_fit/fit.log 2>&1 < /dev/null
grep -q REGDENSE_DONE $L/xc_fit/fit.log && say DONE fit || { say FAIL fit; wait; exit 1; }
[ -s $L/xc_fit/gauss_avg.pt ] && ln -sf $L/xc_fit/gauss_avg.pt $L/xc_avg/gauss_gvi.pt; wait
[ -f $L/ref/samples.pt ] || { say "FAIL no chains, stopping before scores"; exit 1; }
score() { # <out name> <src dir with chains> <gauss file>
  [ -s $3 ] && [ -f $2/ref/samples.pt ] || { say SKIP "score $1 (no file)"; return; }
  grep -q QSLICES_DONE $O/$1.log 2>/dev/null || TS_ROOT=$2 $PY -u q_slices.py --out $O/$1 --src $2 --q $3 --loss $V --n $N --beta $B --gamma $GA --do score --seed 31 > $O/$1.log 2>&1 < /dev/null
  grep -q QSLICES_DONE $O/$1.log && say DONE "score $1" || say FAIL "score $1"; }
score xc_avg $L $L/xc_avg/gauss_gvi.pt
if [ "$PL" = 1 ]; then QA="--q xc_avg=$L/xc_avg/gauss_gvi.pt"; [ -s $L1/xc_avg/gauss_gvi.pt ] && QA="$QA --q xc_avg_run1=$L1/xc_avg/gauss_gvi.pt"
  ( grep -q QCRESCENT_DONE $O/crescent_pairs.log 2>/dev/null || $PY -u q_crescent.py --out $O/crescent_pairs --src $L --n $N --beta $B --gamma $GA $QA --bases 0,1,2,3,4,5,6,7 --pairs 3 > $O/crescent_pairs.log 2>&1 < /dev/null
    grep -q QCRESCENT_DONE $O/crescent_pairs.log && say DONE planes || say FAIL planes ) & fi
score run1fit_on_s2chains $L $L1/xc_avg/gauss_gvi.pt
score s2fit_on_run1chains $L1 $L/xc_avg/gauss_gvi.pt
wait; say DONE all
