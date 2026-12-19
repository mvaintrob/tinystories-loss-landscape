#!/bin/bash
# eNTK Gaussians for one quadratic-loss cell: build, score, rescore the stored fit, dense fit started from the eNTK, score (NOTEBOOK 15.79). Nothing here kills or deletes.
# Usage: q_entk_run.sh <gpu> <klq|mse> <beta> <gamma> <stored fit tag> [mean iters 8] [fit iters 8] [extra regdense_ef args...]
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; LOG=$W/joint.log; GPU=$1; V=$2; N=65498; B=$3; GA=$4; FT=$5; MI=${6:-8}; FI=${7:-8}; shift 7
L=$W/kl/q${V}_WA_n${N}_b${B}_g${GA}; O=$W/slices/q${V}_n${N}_b${B}_g${GA}; C=$W/code; mkdir -p $L $O
export CUDA_VISIBLE_DEVICES=$GPU TS_GAMMA=$GA TS_BETA=$B TS_PREP=$W/data/prepared_big.pt TS_LOSS=lnq TS_ROOT=$L TS_CODE=$W/code_mf TS_RECENTER=$W/kl/qfields_n$N/$V.pt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; unset TS_OFF TS_QKL TS_FIXA TS_FIXW TS_C
say() { echo "$1 q entk $V n$N b$B g$GA $2 $(date -u +%d-%H:%M)UTC" >> $LOG; }; cd $C
score() { [ -s $L/$1/gauss_gvi.pt ] || { say SKIP "score $1 (no file)"; return; }
  grep -q QSLICES_DONE $O/$1.log 2>/dev/null || $PY -u q_slices.py --out $O/$1 --src $L --q $L/$1/gauss_gvi.pt --loss $V --n $N --beta $B --gamma $GA --do score > $O/$1.log 2>&1 < /dev/null
  grep -q QSLICES_DONE $O/$1.log && say DONE "score $1" || say FAIL "score $1"; }
say LAUNCH "(gpu $GPU, fit tag $FT)"
grep -q QENTK_DONE $L/entk.log 2>/dev/null || $PY -u q_entk_box.py --out $L --n $N --beta $B --gamma $GA --miters $MI > $L/entk.log 2>&1 < /dev/null || say FAIL build
say DONE build
P=$W/pack/gauss/q${V}_WA_n${N}_b${B}_g${GA}__$FT
[ -s $P/tri.npy ] && { [ -s $L/$FT/gauss_gvi.pt ] || $PY q_unpack.py $P $L/$FT/gauss_gvi.pt >> $L/entk.log 2>&1; score $FT; }
for t in entk entk_m1 lapm lapm_m1 entk_mfit; do score $t; done
mkdir -p $L/entk_fit
[ $FI -gt 0 ] && { grep -q REGDENSE_DONE $L/entk_fit/fit.log 2>/dev/null || $PY -u regdense_ef.py --out $L/entk_fit --init $L/entk/gauss_gvi.pt --gamma $GA --beta $B --n $N --iters $FI --K 32 --hess 4 "$@" > $L/entk_fit/fit.log 2>&1 < /dev/null || say FAIL "fit from entk"
  say DONE "fit from entk"; mkdir -p $L/entk_fitb; [ -s $L/entk_fit/gauss_best.pt ] && ln -sf $L/entk_fit/gauss_best.pt $L/entk_fitb/gauss_gvi.pt; score entk_fit; score entk_fitb; }
say DONE all
