"""Summed KL of each rung in the four plain-MSE cells that have a score, two independent runs (19 Dec 2026, NOTEBOOK 15.84). Numbers typed from the notebook:
run 1 = chains seed 601 and the W Gaussian fitted from the eNTK Gaussian (slices/qmse_n65498_*/xc_avg.json, H100 box); run 2 = new chains (seed 602) and a fit started
from the prior (slices/qmse_n65498_*_s2/xc_avg.json). The (0.010, 3,000) cell is the 17-18 Dec pair of runs with the approximate curvature formula (15.74).
Usage: q_plot_scores4.py <out png>; env QP_SHOW=gauss adds the single Gaussian (appendix version)."""
import os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
GAUSS = 'gauss' in os.environ.get('QP_SHOW', '')
# prior s.d., beta, [run 1, run 2] of (Ansatz, se, NNGP, se, single Gaussian, se), share of KL(posterior || prior) text
D = [(.010, 3000, [(1.0, .5, 146, 5, 68, 3), (1.6, .4, 141, 5, 73, 3)], '0.4–0.6%'), (.010, 30000, [(14.7, 1.8, 1812, 18, 752, 12), (16.7, 1.5, 1828, 18, 752, 13)], '0.6–0.7%'),
     (.032, 3000, [(71.1, 2.3, 3141, 19, 4779, 52), (74.9, 2.9, 3134, 21, 4827, 49)], '2.3–2.5%'), (.032, 30000, [(335.3, 4.9, 13129, 37, 20345, 184), (344.8, 6.8, 13193, 39, 20615, 169)], '2.9–3.0%')]
C = dict(a='#1f6fb4', n='#5a9a4a', g='#c8452c'); fig, ax = plt.subplots(figsize=(7.6, 5.0)); off = (-.09, .09)
for i, (sd, b, runs, share) in enumerate(D):
    ys = []
    for k, r in enumerate(runs):
        kw = dict(lw=0, elinewidth=1.2, capsize=2, ms=7, zorder=3, mew=1.4); fill = (lambda c: c) if k == 0 else (lambda c: 'white')
        ax.errorbar([i + off[k]], [r[0]], yerr=[r[1]], color=C['a'], marker='o', mfc=fill(C['a']), **kw); ax.errorbar([i + off[k]], [r[2]], yerr=[r[3]], color=C['n'], marker='^', mfc=fill(C['n']), **kw); ys += [r[0], r[2]]
        if GAUSS: ax.errorbar([i + off[k]], [r[4]], yerr=[r[5]], color=C['g'], marker='s', mfc=fill(C['g']), **kw); ys.append(r[4])
    ax.vlines(i, min(ys), max(ys), color='0.88', lw=1, zorder=1); ax.text(i + .17, runs[0][0], share, fontsize=8, color='0.3', va='center', ha='left')
ax.set_yscale('log'); ax.set_xticks(range(len(D))); ax.set_xticklabels(['size %.3f\nβ = %s' % (d[0], f'{d[1]:,}') for d in D], fontsize=9); ax.set_xlim(-.5, len(D) - .35); ax.grid(axis='y', color='0.92', lw=.8); ax.set_axisbelow(True)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
ax.set_ylabel('summed KL to the posterior, nats\nKL(q‖p) + KL(p‖q), total over all 33,024 weights', fontsize=9.5); ax.set_xlabel('neighborhood size (prior s.d. per weight) and β; main neighborhood on the left', fontsize=9)
L = plt.Line2D; h = [L([], [], marker='o', color=C['a'], ls='none', ms=7), L([], [], marker='^', color=C['n'], ls='none', ms=7)]; l = ['Ansatz: Gaussian on W × exact readout', 'Gaussian-process-like Ansatz: prior on W × exact readout']
if GAUSS: h.insert(1, L([], [], marker='s', color=C['g'], ls='none', ms=7)); l.insert(1, 'single Gaussian (same Gaussian on W, readout centre linear in W)')
h += [L([], [], marker='o', color='0.3', ls='none', ms=7), L([], [], marker='o', color='0.3', mfc='white', mew=1.4, ls='none', ms=7)]; l += ['first run', 'second run: new chains, fit restarted from the prior']
fig.legend(h, l, loc='lower center', ncol=2, fontsize=8.3, frameon=False); ax.text(.02, .97, 'grey numbers: Ansatz score as a share of KL(posterior ‖ prior)', transform=ax.transAxes, fontsize=7.8, color='0.3', va='top')
fig.suptitle('How far is each approximation from the posterior? MSE model, 65,498 contexts, two independent runs.', fontsize=10); fig.tight_layout(rect=(0, .12 if GAUSS else .1, 1, .95)); fig.savefig(sys.argv[1], dpi=160); print('wrote', sys.argv[1])
