#!/bin/bash
# Population ("infinite-context") version of the exact-against-Ansatz planes (ansatz_slices.py, NOTEBOOK 15.58). Last block, gamma 1e4, beta 3,000.
# Exact side: mean CE over nested prefixes of the 2,019,726-context pool (--scan). Ansatz: W Gaussian fitted by streaming over the pool
# (gauss_stream.pt, 15.43/15.48) x readout conditional solved on the first <n> pool contexts. Base points: pool-posterior samples (minibatch sampler, h 0.0005).
# Usage: slices_pool.sh <gpu> "<n> <tag> <extra args with ; for spaces>" ...     Outputs slices/pool_b3000_g10000/n<n>_<tag>.{json,log,defs.pt}
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; GPU=$1; shift; B=3000; GA=10000
Q=${QFILE:-$W/kl/ce_WA_stream65536_b3000_g10000/gauss_stream.pt}; CE=$W/sg/pool_b3000_g10000/B256_h0.0005; O=$W/slices/pool_b${B}_g$GA; mkdir -p $O
for job in "$@"; do set -- $job; N=$1; TAG=$2; X=$(echo "$3" | tr ';' ' '); T=$W/kl/lnq_WA_n${N}_b${B}_g$GA; mkdir -p $T
  grep -q SLICES_DONE $O/n${N}_$TAG.log 2>/dev/null && continue
  export CUDA_VISIBLE_DEVICES=$GPU TS_GAMMA=$GA TS_BETA=$B TS_PREP=$W/data/prepared_pool.pt TS_LOSS=lnq TS_ROOT=$T TS_CODE=$W/code_mf; unset TS_OFF TS_QKL TS_FIXA TS_FIXW
  cd $W/code; echo "LAUNCH slices pool n$N $TAG (gpu $GPU) $(date -u +%d-%H:%M)UTC" >> $W/joint.log
  $PY -u ansatz_slices.py --out $O/n${N}_$TAG.json --ce $CE --n $N --beta $B --gamma $GA --q $Q --lean 1 $X > $O/n${N}_$TAG.log 2>&1 \
    && echo "DONE slices pool n$N $TAG $(date -u +%d-%H:%M)UTC" >> $W/joint.log || echo "FAIL slices pool n$N $TAG $(date -u +%d-%H:%M)UTC" >> $W/joint.log
done
