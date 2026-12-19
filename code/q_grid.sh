#!/bin/bash
# 17 Dec: exact rescaling screens through the trained weights on a (prior width, temperature) grid, 65,498 contexts, no pool. Usage: q_grid.sh <gpu> <klq|mse>
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; V=$2; cd $W/code; mkdir -p $W/slices/grid
for GA in 10000 1000 100 10; do for B in 300 3000 30000 300000; do
  CUDA_VISIBLE_DEVICES=$1 $PY -u q_screen.py --out $W/slices/grid/q${V}_b${B}_g${GA} --prep $W/data/prepared_big.pt --fields $W/kl/qfields_n65498/$V.pt --loss $V --n 65498 --beta $B --gamma $GA --bases tw --nlog 200 > $W/slices/grid/q${V}_b${B}_g${GA}.log 2>&1
done; done
echo "DONE q grid $V $(date -u +%d-%H:%M)UTC" >> $W/joint.log
