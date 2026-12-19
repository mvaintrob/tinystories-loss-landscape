# Where each table and picture comes from

Paths are relative to this repository. "Not recorded" means the exact command line was not written down; the script and its inputs are known.

## Pictures

| Picture (`post/figs/`) | Drawn by | From | Computed by | Notes |
|---|---|---|---|---|
| `header_ring_softest.png` | `q_crescent_gallery.py` | `results/mse/qmse_n65498_b3000_g1000/crescent_fine.pt` | `q_crescent.py` (`q_crescent_run.sh`); fit `regdense_xc.py` | Plane: chain 4, softest × second-softest direction. Command not recorded. Axis notes added by hand afterwards. |
| `compare_ring_softest_twowells.png` | `q_crescent_gallery.py` | same file | same | Left: the header plane. Right: chain 1, second × third softest. Command not recorded. |
| `pool_stab.png` | `pool_slices_plot.py` | `results/true_loss/pool_b3000_g10000/*.json` | `ansatz_slices.py` (`slices_pool.sh`, `pool_stage1.sh`, `pool_stage2b.sh`); samples `sgmc.py`; contexts `prep_pool.py` | Command not recorded. |
| `fbar_unexplained.png` | `headline_chart_fbar.py` | `results/true_loss/cells.json` | the five rows of the true-loss table, collected from the score files and annealing runs | The 1,024-context row (Ansatz 53 nats) and some other entries were typed in from the lab notebook; the stored score files of that row give 76 and 63 for two earlier fits. |
| `main16384_main.png` | `ansatz_slices_plot.py` | `results/true_loss/main16384_planes_merged.json` | `ansatz_slices.py` (`slices_run.sh`); fit `cedense.py` | The merge of three plane files into one was done by hand. |
| `mse_grid_nogauss.png` | `q_plot_screen.py grid` with `QP_HIDE=gauss` | `results/mse/grid/*.json` | `q_screen.py` (`q_grid.sh`) | The per-experiment grids (`*_screen.pt`, 80 MB) are not included. |
| `mse_marg_qmse_b30000_g1000.png` | `q_marg.py` (`q_marg_all.sh`) | the first run's chains; summary in `results/mse/marginals/` | `mf.py ref` (`q_cell.sh`) | Chains not included. |
| `mse_scores_two_runs_nogauss.png` | `q_plot_scores4.py` | numbers typed from the score files below | | |
| `mse_observables_main.png` | `q_obs_plot.py` | `results/mse/qmse_n65498_b30000_g10000_s2/obs.{json,pt}` | `q_obs.py` (`q_obs.sh`) | |

## Tables

| Table | From | Computed by |
|---|---|---|
| True loss: reduced free energy and unexplained share | `results/true_loss/cells.json`, `results/true_loss/scores/*/cecond_cedense_vg*.json` | `cecond.py`; fits `cedense.py`; free energy by annealing (`temper.py`) for the β = 3,000 and 1,024-context rows and by the two-sided sample estimate for β = 10,000 and 30,000 (field `F_how`) |
| MSE scores, run 1 / run 2 | `results/mse/<experiment>/xc_avg.json` and `<experiment>_s2/xc_avg.json`; first row `dense1.json`; cross scores `run1fit_on_s2chains.json`, `s2fit_on_run1chains.json` | `q_slices.py --do score` (`q_rep2.sh`, `q_cross.sh`); fits `regdense_xc.py` |
| True loss of draws (observables) | `results/mse/<experiment>_s2/obs.json` | `q_obs.py` |
| Appendix: optimized full Gaussian | `results/mse/<experiment>_s2/fullgauss*.json` (start, iterates and final scores; `fullgauss_r2`, `fullgauss_c2`, `fullgauss_c3` are continuations; the appendix table uses the averaged precision of `fullgauss_r2`, `fullgauss` and `fullgauss_c3`) | `q_fullgauss.py` (`q_fullgauss.sh`, `q_fullgauss_refine.sh`) |
| Draws of the per-neuron-block Ansatz in the observables table | `results/mse/<experiment>_s2/obs.json`; block fits scored in `bd_prec.json`, `bd_marg.json` | `q_blockdiag.py` (`q_bd.sh`), `q_obs.py` |

Experiment folders are named `qmse_n<contexts>_b<β>_g<γ>`, where the neighborhood size (prior standard deviation per weight) is `γ^(−1/2)`: `g10000` is 0.010 and `g1000` is 0.032.

## Appendix

`post/appendix.md` holds the precise statements the post points to. Its pictures are in `post/figs/`: `pool_ansatz.png` (`pool_slices_plot.py`, from `results/true_loss/pool_b3000_g10000/`), `hero_main.png` and `hero_b30000_hero_main.png` (`hero_plot.py`, from `results/true_loss/single_gaussian_planes/*_hero.json`, computed by `hero_slice.py`), `mse_crescent_gallery.png` (`q_crescent_gallery.py`, from the two `crescent_fine.pt` files) and `mse_scores_two_runs.png` (`q_plot_scores4.py`). The re-centering check is `hero_recentre2.py` (`*_hero_recentre2.json`); the soft-direction table is from the `crescent_fine.json` and `crescent_pairs.json` files. Its observables, information and coupling numbers are in `results/mse/<experiment>_s2/obs.json`, its sample-dependence tables in `results/mse/finite_data/`.

## Known gaps

- The two sampled-loss entries of the true-loss table for 16,384 and 1,024 contexts are from the lab notebook, not from a stored file.
- The fitted Gaussians, the chains and the prepared data are not stored here.
- Three numbers in the prose have no stored file and come from the lab notebook: the 0.74 quoted for the true loss, the "1.3% vs 0.4%" comparison, and the true-loss single-Gaussian scores 97 and 929.
- `noln.py finetune` and `noln.py prep` read a token file of an older project; `prep_pool.py` with the included token list replaces them.
- `mf.py check` imports a module from an older project; no other command needs it.

## Finite-data check

`results/mse/finite_data/`: the MSE pipeline repeated on 4,096 contexts and on two disjoint sets of 16,384 (`code/q_nrun.sh`), the per-context loss statistics of each posterior (`code/q_fd.py`, files `fd.json`), and scores of a Gaussian fitted on one sample against the posterior of another (`code/q_ncross.sh`, folder `cross90/`). These are the numbers of the appendix section "How much the result depends on the sample of contexts".
