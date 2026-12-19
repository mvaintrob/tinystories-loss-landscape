#!/bin/bash
# Remaining cells for the eNTK comparison (replaces q_entk_master.sh after the laptop upload stalled, 19 Dec 00:10 UTC): waits only for each cell's posterior samples
# (complete file, 169084457 bytes); the stored fit is rescored only where its compact Gaussian arrived whole. Nothing here kills or deletes.
W=/workspace/ts_wgauss_20261210; LOG=$W/joint.log; N=65498
run() { V=$1; B=$2; GA=$3; FT=$4; shift 4; c=q${V}_WA_n${N}_b${B}_g${GA}
  until [ "$(stat -c %s $W/kl/$c/ref/samples.pt 2>/dev/null)" = 169084457 ]; do sleep 30; done; sleep 3
  bash $W/code/q_entk_run.sh 0 $V $B $GA $FT "$@" > $W/launch/entk_${V}_b${B}_g${GA}.out 2>&1 < /dev/null; }
WIDE="--eta 0.35 --efloor 1.0 --always_clamp 1 --clip 400"
run mse 30000 1000 dense5b 8 16 $WIDE
run klq 3000 1000 dense5b 8 16 $WIDE
run klq 30000 1000 dense5b 8 16 $WIDE
run mse 3000 100 dense5b 8 16 $WIDE
run klq 3000 100 dense5b 8 16 $WIDE
run mse 3000 10000 dense1 8 8
run klq 3000 10000 dense1 8 8
echo "DONE q entk master2 $(date -u +%d-%H:%M)UTC" >> $LOG
