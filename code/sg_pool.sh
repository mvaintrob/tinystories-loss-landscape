#!/bin/bash
# Minibatch sampler on the large pool (the "infinite data" stand-in). Usage: sg_pool.sh <beta> <gamma> <B> <h> [T] [warmT]
# Chains: half from the checkpoint, half from prior draws. Loss is traced on a fixed random 16,384-context subset of the pool.
W=/workspace/ts_wgauss_20261210; B0=$1; GA=$2; B=$3; H=$4; N=${NPOOL:-2019726}; O=$W/sg/pool_b${B0}_g${GA}/B${B}_h$H; mkdir -p $O
export TS_GAMMA=$GA TS_BETA=$B0 TS_PREP=$W/data/prepared_pool.pt TS_LOSS=ce TS_CODE=${MFCODE:-$W/code_mf} TS_ROOT=$O; unset TS_OFF TS_QKL TS_FIXA TS_FIXW
cd $W/code
/venv/main/bin/python -u sgmc.py --out $O --n $N --beta $B0 --gamma $GA --B $B --h $H --T ${5:-300} --warmT ${6:-100} --evalT 0.5 --saveT 5 --evaln 16384 --init mixed ${EXTRA:-} > $O/run.log 2>&1
grep -q SGMC_DONE $O/run.log && echo DONE sg_pool b$B0 g$GA B$B h$H $(date +%d-%H:%M) >> $W/joint.log || echo FAIL sg_pool b$B0 g$GA B$B h$H >> $W/joint.log
