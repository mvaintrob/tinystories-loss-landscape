#!/bin/bash
# New box from model.pt and the token list alone: rebuild prepared_big.pt (65,498 contexts), then the 2,019,726-context pool.
# Needs: data/noln_model/noln/model.pt, data/prepared_big_tokens.pt, code/noln.py.
W=/workspace/ts_wgauss_20261210; M=$W/data/noln_model; export HF_HOME=/workspace/.hf_home NOLN_CODE=$W/code NOLN_OUT=$M; cd $W/code
/venv/main/bin/python -u prep_pool.py --out $W/data/prepared_big.pt > $W/launch/prep_big.out 2>&1 && echo DONE prep_big $(date +%d-%H:%M) >> $W/joint.log || { echo FAIL prep_big >> $W/joint.log; exit 1; }
ln -sf $W/data/prepared_big.pt $M/noln/prepared_big.pt
/venv/main/bin/python -u prep_pool.py --out $W/data/prepared_pool.pt > $W/launch/prep_pool.out 2>&1 && echo DONE prep_pool $(date +%d-%H:%M) >> $W/joint.log || echo FAIL prep_pool >> $W/joint.log
