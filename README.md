# The local loss landscape of TinyStories: code and results for the post

This repository holds what the post uses: the text, its pictures, the code that produced each table and picture, the small result files they were made from, and the two files from which everything else can be recomputed (the model and the list of contexts).

- `post/post.md` is the post and `post/appendix.md` its appendix (precise statements, the single-Gaussian comparison, how the fits were done, dependence on the sample of contexts); `post/figs/` holds exactly the pictures the two use.
- `code/` holds the Python modules and the shell launchers, which record the settings of each run. `code_mf/` holds the model wrapper and sampler (`mf.py`) and the annealing code (`temper.py`).
- `data/` holds the LayerNorm-free model and the token list of the 65,498 contexts.
- `results/true_loss/` and `results/mse/` hold the result files behind the tables and pictures.
- `PROVENANCE.md` maps every table and picture to its script, its input files and what is missing.

## What is studied

The last MLP block of [TinyStories-1M](https://huggingface.co/roneneldan/TinyStories-1M) with LayerNorm removed by fine-tuning: the incoming matrix `W` (256 × 65 with the bias) and the readout `A` (256 × 64), 33,024 weights, every other weight fixed.
The landscape is the distribution `prior × exp(−β × loss)` with a Gaussian prior centred on the trained weights. Two losses: the network's next-token cross-entropy, and a squared
distance from the trained block's output (the MSE model). The approximation ("Ansatz") is one Gaussian on `W` times a Gaussian on `A` given `W`.

## Model and data

- `data/noln_model/noln/model.pt`: TinyStories-1M fine-tuned on the [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories) with its LayerNorms removed (`code/noln.py finetune`). The fine-tune is not bit-reproducible, so the file is included.
- `data/prepared_big_tokens_i32.pt.gz`: the 65,498 contexts (token ids) used throughout.
- `data/prepared_big.json`: check sums of the prepared data file that `code/boot_rep2.sh` rebuilds from the two files above (block inputs, residual stream and base losses per context).

The 2,019,726-context pool of the fresh-data check is rebuilt from the dataset by `code/setup_newbox.sh` (about 8 minutes).

## Running it

The code was run on rented GPU machines and keeps their layout: the repository is expected at `/workspace/ts_wgauss_20261210` and the interpreter at `/venv/main/bin/python`. Either clone it there or change the two variables `W` and `PY` at the top of each launcher. Then

```bash
pip install -r requirements.txt
```

```bash
bash code/boot_rep2.sh
```

builds `data/prepared_big.pt` and the loss fields of the MSE model (`kl/qfields_n65498/`) in about a minute; compare the sums it prints with `data/prepared_big.json` and `results/mse/qfields_n65498_info.json`. After that, for example, `bash code/q_rep2.sh 0 30000 10000` runs one MSE experiment end to end on GPU 0 (chains, fit, scores) and writes to `kl/` and `slices/`.

Settings are passed through environment variables, which the launchers set: `TS_PREP` (prepared data file), `TS_LOSS` (`lnq` for the quadratic models, `ce` for the true loss), `TS_RECENTER` (loss fields of the MSE model), `TS_BETA`, `TS_GAMMA` (prior precision; the neighborhood size is `γ^(−1/2)`), `TS_ROOT` (output folder of an experiment) and `TS_CODE` (the folder holding `mf.py`).

Everything is double precision. One job uses one GPU; the chains need about 10 GB, the fit of the Gaussian on `W` about 36 GB, the fit against the two-million-context pool about 55 GB. Timings on an H100: chains and fit of one MSE experiment about 45 minutes each; annealing for the true loss at 65,498 contexts about 15 hours per direction.

| Step | Script | Launcher |
|---|---|---|
| Prepared data, loss fields of the MSE model | `prep_pool.py`, `q_fields.py` | `boot_rep2.sh`, `setup_newbox.sh` |
| Monte Carlo chains of the landscape | `mf.py ref` | `q_cell.sh`, `q_rep2.sh`, `ce_ref.sh` |
| Fit of the Gaussian on `W`, MSE model | `regdense_xc.py` | `q_rep2.sh`, `q_xc_master.sh` |
| Fit, true loss | `regfit.py`, `regdense.py` (start), `cedense.py` | `q_cell.sh`, `cefit_cell.sh`, `cefit_vg2.sh`, `stream_fit.sh` |
| Scores (both KL divergences, free energy) | `q_slices.py --do score` (MSE), `cecond.py`, `ce_score.py` (true loss) | `q_rep2.sh`, `q_cross.sh`, `qpool.sh`, `ce_joint.sh` |
| Free energy by annealing | `temper.py` | `ce_ref.sh` |
| Slices and pictures | `q_screen.py`, `q_crescent.py`, `ansatz_slices.py` and the `*_plot.py` scripts | `q_grid.sh`, `q_crescent_run.sh`, `slices_run.sh`, `slices_pool.sh` |
| Observables of draws, information and coupling per neuron | `q_obs.py`, `q_blockdiag.py` | `q_obs.sh`, `q_bd.sh` |
| eNTK comparisons | `q_entk_box.py`, `regdense_ef.py` | `q_entk_run.sh`, `q_entk_master2.sh` |
| Optimized full-covariance Gaussian on all weights | `q_fullgauss.py` | `q_fullgauss.sh` |
| Finite-data numbers (appendix) | `q_fd.py` | `q_fd.sh`, `q_nrun.sh`, `q_ncross.sh` |

Comments in the code cite entries of the lab notebook ("NOTEBOOK 15.84") and name the machines the runs were on ("box 1", "H200"); the notebook is not part of this repository.

## What is not here

- The prepared data file, the Monte Carlo chains and the fitted Gaussians (hundreds of MB to several GB each). They are recomputed by the steps above.
- Analyses that did not make it into the post or its appendix.

## Licence

Code: MIT (see `LICENSE`). The model is a fine-tune of TinyStories-1M and the contexts are taken from the TinyStories dataset (Eldan and Li, 2023); their terms apply to those two files.
