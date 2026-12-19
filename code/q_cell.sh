#!/bin/bash
# One joint (W, A) cell for a quadratic loss centred at the trained model (klq or mse; fields from q_fields.py), LayerNorm-free last block (17 Dec):
# reference chains (4 from the trained weights, 4 from the prior), target check against true CE, block then dense q(W) fitted without chains.
# Scoring and slices are separate (q_slices.py). Same steps and settings as recentre_cell.sh. Nothing here kills or deletes.
# Usage: q_cell.sh <gpu> <klq|mse> <n> <beta> <gamma> [block iters] [block K] [dense iters] [dense K]
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; LOG=$W/joint.log; GPU=$1; V=$2; N=$3; B=$4; GA=$5; BI=${6:-80}; BK=${7:-16}; DI=${8:-12}; DK=${9:-32}
L=$W/kl/q${V}_WA_n${N}_b${B}_g${GA}; mkdir -p $L/regfit_block $L/regdense; C=$W/code
export CUDA_VISIBLE_DEVICES=$GPU TS_GAMMA=$GA TS_BETA=$B TS_PREP=$W/data/prepared_big.pt TS_LOSS=lnq TS_ROOT=$L TS_CODE=$W/code_mf TS_RECENTER=$W/kl/qfields_n$N/$V.pt; unset TS_OFF TS_QKL TS_FIXA TS_FIXW TS_C
[ -s $TS_RECENTER ] || { echo "FAIL q cell $V: no fields file" >> $LOG; exit 1; }
G="--gamma $GA --beta $B --n $N"; say() { echo "$1 q cell $V n$N b$B g$GA $2 $(date -u +%d-%H:%M)UTC" >> $LOG; }; say LAUNCH "(gpu $GPU)"
( cd $TS_CODE; [ -f $L/ref/samples.pt ] || $PY -u mf.py ref $G --tag ref --chains 8 --warmup 1200 --steps 1600 --thin 10 --seed 601 > $L/ref.log 2>&1 || say FAIL ref
  cd $C; [ -f $L/ref/samples.pt ] && $PY twin_vs_ce.py $L $N > $L/twin_vs_ce.json 2> $L/twin_vs_ce.err; say DONE "ref+target check" ) &
cd $C
grep -q REGFIT_DONE $L/regfit_block/fit.log 2>/dev/null || $PY -u regfit.py --out $L/regfit_block $G --iters $BI --K $BK --decay 40 > $L/regfit_block/fit.log 2>&1 || { say FAIL regfit; wait; exit 1; }
say DONE regfit
grep -q REGDENSE_DONE $L/regdense/fit.log 2>/dev/null || $PY -u regdense.py --out $L/regdense --init $L/regfit_block/gauss_gvi.pt $G --iters $DI --K $DK --hess 4 > $L/regdense/fit.log 2>&1 || { say FAIL regdense; wait; exit 1; }
say DONE regdense; wait; say DONE all
