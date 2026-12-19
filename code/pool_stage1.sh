#!/bin/bash
# Stage 1 of the population planes (NOTEBOOK 15.58): exact side only, with the context-count scan over the whole pool; directions and axis units from
# the 65,536-context conditional (one base solve per job). Writes n65536_<tag>.defs.pt for stage 2 (pool_stage2.sh). One job per GPU.
W=/workspace/ts_wgauss_20261210; SCAN="4096,16384,65536,262144,524288,786432,1048576,1310720,1572864,1835008,2019726"; C="--ns;5;--nt;25;--nt2;13;--scan;$SCAN;--exact-only;1"
nohup $W/code/slices_pool.sh 0 "65536 s0a --bases;s0;--wdirs;shift,stiff;--check;1;$C" > /dev/null 2>&1 < /dev/null &
nohup $W/code/slices_pool.sh 1 "65536 s4a --bases;s4;--wdirs;shift,stiff;$C" > /dev/null 2>&1 < /dev/null &
nohup $W/code/slices_pool.sh 2 "65536 s0b --bases;s0;--wdirs;rand,rel;$C" > /dev/null 2>&1 < /dev/null &
nohup $W/code/slices_pool.sh 3 "65536 s4b --bases;s4;--wdirs;rand,rel;$C" > /dev/null 2>&1 < /dev/null &
sleep 2
