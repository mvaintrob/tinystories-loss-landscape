#!/bin/bash
# H200: streaming fit at beta 3,000 on 14 fresh 65,536-context pool blocks (blocks 1..14), from the 16,384-prefix CE fit; then the result
# (W Gaussian x self-consistent readout conditional on block 0) against the pool posterior, and the same score for a one-block fit is the
# 65,498 cell on box 1 (J = 77.6). Also the prior rows for the 16,384 cell against the pool (first, 1.2 h).
W=/workspace/ts_wgauss_20261210; export PREP=$W/data/prepared_pool.pt MFCODE=/workspace/ts_meanfield_20261206
echo "LAUNCH stream_h200: qpool n16384 with prior vs pool; stream_fit n65536 b3000 x14; qpool stream vs pool $(date +%d-%H:%M)" >> $W/joint.log
KQ=16 NXI=16 bash $W/code/qpool.sh 16384 3000 10000 $W/kl/ce_WA_n16384_b3000_g10000/cedense_vg2/gauss_gvi.pt $W/sg/pool_b3000_g10000/B256_h0.002 poolprior_h0.002
bash $W/code/stream_fit.sh 65536 3000 10000 $W/kl/ce_WA_n16384_b3000_g10000/cedense_vg2/gauss_gvi.pt 14 4 1 stream || exit 1
KQ=16 NXI=16 NOPRIOR=1 bash $W/code/qpool.sh 65536 3000 10000 $W/kl/ce_WA_stream65536_b3000_g10000/gauss_stream.pt $W/sg/pool_b3000_g10000/B256_h0.002 stream_pool_h0.002
