import os
"""Pictures for NOTEBOOK 15.89 from q_obs.py output. Usage: q_obs_plot.py <obs prefix (without .json/.pt)> <out png> <cell label>"""
import json, sys, numpy as np, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = json.load(open(sys.argv[1] + '.json')); A = torch.load(sys.argv[1] + '.pt', map_location='cpu', weights_only=False); lab = sys.argv[3]; beta = R['beta']
CA, CN, CB = '#1f6fb4', '#5a9a4a', '#b8860b'; import matplotlib.ticker; fig, ax = plt.subplots(2, 3, figsize=(16.5, 10.6)); F = R['function']; npn = lambda t: t.double().numpy()
def sc(a, xk, yk, key, rungs, title, xl, yl, log=False, s=3):
    lo, hi = np.inf, -np.inf
    for nm, col, name in rungs:
        if 'fn_' + nm not in A: continue
        x = npn(A['fn_post'][key]); y = npn(A['fn_' + nm][key]); a.scatter(x, y, s=s, color=col, alpha=.25 if len(x) > 1000 else .7, lw=0, label='%s (correlation %.2f)' % (name, F[nm]['full_vs_post_full'][key]), rasterized=True); lo = min(lo, x.min(), y.min()); hi = max(hi, x.max(), y.max())
    if log: a.set_xscale('log'); a.set_yscale('log')
    a.plot([lo, hi], [lo, hi], color='0.4', lw=.8, zorder=0); a.set_title(title, fontsize=10); a.set_xlabel(xl, fontsize=9); a.set_ylabel(yl, fontsize=9); lg = a.legend(fontsize=8, frameon=False, markerscale=3)
    for h in lg.legend_handles: h.set_alpha(1)
c = F['ceiling_post_half_vs_half']; h = F['ansatz']['half_vs_post_other_half']
sc(ax[0, 0], 0, 0, 'dce', [('ansatz', CA, 'Ansatz draws')], 'Which contexts get worse?\nhalf against half: Ansatz–posterior %.2f, posterior–posterior %.2f' % (h['dce'], c['dce']),
   'posterior samples: mean change of the true next-token loss\non a context (nats, relative to the trained model;\none dot per context)', 'the same for draws from the approximation')
SER = [x for x in [('nngp', CN, 'prior on W × exact readout'), ('ansatz', CA, 'Ansatz draws')] if x[0] not in os.environ.get('OBS_HIDE', '').split(',')]   # OBS_HIDE=nngp: main-text picture
sc(ax[0, 1], 0, 0, 'var', SER, 'How much does the block\'s output vary on each context?\nhalf against half: Ansatz–posterior %.3f, posterior–posterior %.3f' % (h['var'], c['var']),
   'posterior samples: variance of the block output\non a context (summed over the 64 output coordinates;\none dot per context)', 'the same for draws from the approximation', log=True)
sc(ax[0, 2], 0, 0, 'dgate', SER, 'Which neurons fire more or less often?\nhalf against half: Ansatz–posterior %.2f, posterior–posterior %.2f' % (h['dgate'], c['dgate']),
   'posterior samples: change in the share of contexts\non which a neuron\'s input is positive\n(relative to the trained model; one dot per neuron)', 'the same for draws from the approximation', s=14)
I = A['info']; P = A['imp']; a = ax[1, 0]; x = beta * npn(P['own_loss_rise']); a.scatter(x, npn(I['ktot']), s=16, color='#1b2a41', label='all of the neuron\'s weights (rank correlation %.2f)' % R['info']['spearman']['ktot']['own_loss_rise'], zorder=3); a.scatter(x, npn(I['kin']), s=9, color=CA, alpha=.6, label='incoming weights only (%.2f)' % R['info']['spearman']['kin']['own_loss_rise'])
a.scatter(x, npn(I['kout']), s=9, color=CB, alpha=.6, label='readout weights only (%.2f)' % R['info']['spearman']['kout']['own_loss_rise']); a.set_xscale('log'); a.set_yscale('log'); a.legend(fontsize=8, frameon=False)
a.set_title('Is a constrained neuron an important one?', fontsize=10); a.set_xlabel('importance: β × rise of the MSE loss when the neuron\'s\nactivation is replaced by its mean\n(nats; trained model; one dot per neuron)', fontsize=9); a.set_ylabel('information: KL of the neuron\'s weights\nfrom the prior under the Ansatz (nats)', fontsize=9)
a = ax[1, 1]; iu = np.triu_indices(256, 1); mi = npn(A['mi'])[iu]; gn = npn(A['overlaps']['gauss_newton_block'])[iu]; ra = np.abs(npn(A['rc'])[iu]); o = np.argsort(ra); s_ = a.scatter(gn[o], mi[o], s=3, c=ra[o], cmap='viridis', alpha=.5, lw=0, rasterized=True, vmin=0, vmax=min(1, np.quantile(ra, .999)))
a.set_xscale('log'); a.set_yscale('log'); a.set_ylim(max(mi.min(), 1e-6), mi.max() * 1.5); a.set_xlim(max(gn.min(), gn.max() * 1e-7), gn.max() * 1.5); plt.colorbar(s_, ax=a).set_label('|readout overlap| of the two neurons', fontsize=8)
a.set_title('Which neurons are coupled?\nrank correlation %.2f; with activation correlation alone %.2f' % (R['coupling']['spearman_mi']['gauss_newton_block'], R['coupling']['spearman_mi']['abs_activation_corr']), fontsize=10)
a.set_xlabel('predicted coupling: |readout overlap| × size of the shared\ninput-curvature block (trained model, fixed readout;\none dot per pair of neurons)', fontsize=9); a.set_ylabel('mutual information between the two neurons\' incoming weights\nunder the fitted Gaussian (nats)', fontsize=9)
a = ax[1, 2]; srt = np.sort(mi)[::-1]; cum = np.cumsum(srt) / srt.sum(); fr = np.arange(1, len(srt) + 1) / len(srt); a.plot(fr, cum, color=CA, lw=1.6); a.plot(fr, fr, color='0.6', lw=.8, ls='--', label='if every pair were equally coupled'); a.legend(fontsize=8, frameon=False, loc='upper left'); a.set_xscale('log'); a.set_xlim(1e-4, 1)
a.set_title('How concentrated is the coupling?\ntop 1%% of pairs: %.0f%% of the total; total over pairs %.0f nats' % (100 * R['coupling']['top1pct_share_mi'], R['coupling']['sum_pairwise_mi']), fontsize=10); a.set_xlabel('share of the 32,640 pairs of neurons, most coupled first', fontsize=9); a.set_ylabel('share of the summed pairwise mutual information', fontsize=9)
for a in ax.flat:
    for sp in ('top', 'right'): a.spines[sp].set_visible(False)
    a.tick_params(labelsize=8); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
fig.suptitle('Three observables, MSE model, %s: %d posterior samples against %d draws, 16,384 contexts' % (lab, R['function']['scalars']['post']['n'], R['function']['scalars']['ansatz']['n']), fontsize=11); fig.tight_layout(rect=(0, 0, 1, .97), h_pad=2.5, w_pad=2.0); fig.savefig(sys.argv[2], dpi=140); print('wrote', sys.argv[2])
