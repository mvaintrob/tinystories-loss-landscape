#!/bin/bash
# New box for NOTEBOOK 15.84 (2x H200, 19 Dec): tokens -> prepared_big.pt -> loss fields (klq, mse). No pool. Nothing here kills or deletes.
W=/workspace/ts_wgauss_20261210; PY=/venv/main/bin/python; cd $W; mkdir -p launch kl slices
echo "BOOT start $(date -u +%d-%H:%MUTC)" >> $W/joint.log
/venv/main/bin/pip install -q transformers huggingface_hub matplotlib > $W/launch/pip.out 2>&1
gunzip -kc data/prepared_big_tokens_i32.pt.gz > data/prepared_big_tokens.pt; md5sum data/prepared_big_tokens.pt data/noln_model/noln/model.pt >> $W/launch/pip.out
export CUDA_VISIBLE_DEVICES=0 HF_HOME=/workspace/.hf_home NOLN_CODE=$W/code NOLN_OUT=$W/data/noln_model
( cd code; $PY -u prep_pool.py --out $W/data/prepared_big.pt > $W/launch/prep_big.out 2>&1 ) && echo "DONE prep_big $(date -u +%d-%H:%MUTC)" >> $W/joint.log || { echo "FAIL prep_big" >> $W/joint.log; exit 1; }
ln -sf $W/data/prepared_big.pt $W/data/noln_model/noln/prepared_big.pt
export TS_GAMMA=1000 TS_BETA=3000 TS_PREP=$W/data/prepared_big.pt TS_LOSS=lnq TS_ROOT=$W/kl/qfields_n65498 TS_CODE=$W/code_mf; unset TS_RECENTER TS_OFF TS_QKL TS_FIXA TS_FIXW TS_C
( cd code; $PY -u q_fields.py 65498 $W/kl/qfields_n65498 > $W/launch/q_fields.out 2>&1 ) && echo "DONE q_fields $(date -u +%d-%H:%MUTC)" >> $W/joint.log || { echo "FAIL q_fields" >> $W/joint.log; exit 1; }
echo "BOOT end $(date -u +%d-%H:%MUTC)" >> $W/joint.log
