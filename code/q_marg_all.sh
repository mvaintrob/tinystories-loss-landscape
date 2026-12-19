#!/bin/bash
W=/workspace/ts_wgauss_20261210; cd $W; export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8; mkdir -p figs/marg
name() { case $1 in klq) echo "KL-quadratic loss";; mse) echo "Plain MSE";; esac; }
sd() { case $1 in 10000) echo 0.010;; 1000) echo 0.032;; 100) echo 0.10;; 10) echo 0.32;; esac; }
fmt() { echo $1 | sed -e ':a' -e 's/\([0-9]\)\([0-9]\{3\}\)\(,\|$\)/\1,\2\3/' -e 'ta'; }
for V in klq mse; do for spec in "30000 10000" "3000 1000" "30000 1000" "3000 100"; do set -- $spec
  ( /venv/main/bin/python code/q_marg.py data/prepared_big.pt kl/q${V}_WA_n65498_b$1_g$2/ref/samples.pt 65498 $2 figs/marg/q${V}_b$1_g$2 "$(name $V), prior s.d. $(sd $2), β = $(fmt $1), 65,498 contexts" > figs/marg/q${V}_b$1_g$2.out 2>&1 & )
done; done; sleep 1; echo started
