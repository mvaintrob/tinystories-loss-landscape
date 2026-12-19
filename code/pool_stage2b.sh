#!/bin/bash
# Stage 2 of the population planes, started early on the GPUs the headline re-score has left (replaces pool_stage2.sh, whose waiter was stopped by PID).
# GPUs 0, 1, 3 now; the GPU-2 job waits for re-score part p2 (55 GB + 21 GB would not fit safely beside it).
W=/workspace/ts_wgauss_20261210; O=$W/slices/pool_b3000_g10000; LOG=$W/joint.log; COMMON="--ns;5;--nt;25;--nt2;13"
echo "LAUNCH pool_stage2b (262,144-context conditional; GPUs 0,1,3 now, GPU 2 after re-score p2) $(date -u +%d-%H:%M)UTC" >> $LOG
nohup $W/code/slices_pool.sh 0 "262144 s0a --bases;s0;--wdirs;shift,stiff;--defs;$O/n65536_s0a.defs.pt;--check;1;$COMMON" "262144 resid --bases;none;--wdirs;shift,stiff,rel;--resid;8" > /dev/null 2>&1 < /dev/null &
nohup $W/code/slices_pool.sh 1 "262144 s4a --bases;s4;--wdirs;shift,stiff;--defs;$O/n65536_s4a.defs.pt;$COMMON" > /dev/null 2>&1 < /dev/null &
nohup $W/code/slices_pool.sh 3 "262144 s4b --bases;s4;--wdirs;rand,rel;--defs;$O/n65536_s4b.defs.pt;$COMMON" > /dev/null 2>&1 < /dev/null &
until [ $(grep -c "DONE db n65498 b3000 g10000\|FAIL db n65498 b3000 g10000" $LOG) -ge 4 ]; do sleep 60; done
nohup $W/code/slices_pool.sh 2 "262144 s0b --bases;s0;--wdirs;rand,rel;--defs;$O/n65536_s0b.defs.pt;$COMMON" > /dev/null 2>&1 < /dev/null &
wait
