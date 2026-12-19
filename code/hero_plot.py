"""Figures from hero_slice.py's JSON: exact posterior, Ansatz and the single joint Gaussian on readout planes through posterior samples.
hero_main.png : one sample (--base), the plane chosen where the single Gaussian is furthest off, next to a control plane (two random directions).
hero_all.png  : the chosen plane for every sample.
Level sets 0.5, 2 and 4.5 nats above each curve's own minimum on the plane (1, 2 and 3 s.d. contours of a 2-D Gaussian).
Usage: hero_plot.py <hero.json> <out dir> [--base s0] [--title-cell "..."]"""
import argparse, json, os, textwrap
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
INK, BLUE, RED, GREY = '#191919', '#257de0', '#d03b3b', '#666666'; LV = [.5, 2., 4.5]


def panel(ax, p, legend=False, small=False, two=False):
    s, t = np.array(p['s']), np.array(p['t']); E, A, G = (np.array(p[k]).T for k in ('E', 'Qsc', 'Qlin'))
    ax.contour(s, t, G, levels=LV, colors=RED, linewidths=1.6, linestyles='solid'); ax.contour(s, t, E, levels=LV, colors=INK, linewidths=2.4); ax.contour(s, t, A, levels=LV, colors=BLUE, linewidths=1.5, linestyles='dashed')
    for Z, c, mk in ((G, RED, 'o'), (E, INK, '+'), (A, BLUE, 'o')):
        j, i = np.unravel_index(np.argmin(Z), Z.shape); ax.plot(s[i], t[j], marker=mk, color=c, ms=11 if mk == '+' else 5, mew=2.2 if mk == '+' else 1, ls='', zorder=6)
    ax.plot(*p['sample_at'], marker='*', color=GREY, ms=11, mec='white', mew=.8, ls='', zorder=7); ax.set_aspect('equal'); ax.grid(color='#e6e6e6', lw=.6); ax.set_axisbelow(True); ax.tick_params(labelsize=8)
    kl = 'KL(exact ‖ ·) on this plane:  Ansatz %.4f nats,  single Gaussian %.3g nats' % (p['kl_sc']['kl_exact_q'], p['kl_lin']['kl_exact_q'])
    if small: kl = 'KL(exact ‖ ·): Ansatz %.4f, Gaussian %.3g nats' % (p['kl_sc']['kl_exact_q'], p['kl_lin']['kl_exact_q'])
    if two: kl = 'KL(exact ‖ ·) on this plane:\nAnsatz %.4f nats,\nsingle Gaussian %.3g nats' % (p['kl_sc']['kl_exact_q'], p['kl_lin']['kl_exact_q'])
    ax.text(.02, .03, kl, transform=ax.transAxes, fontsize=7.5 if small else 8.5, color=INK, va='bottom', ha='left', bbox=dict(fc='white', ec='#cccccc', alpha=.9, pad=2.5))


def main(a):
    d = json.load(open(a.json)); P = d['panels']; os.makedirs(a.out, exist_ok=True); cell = a.title_cell
    H = [plt.Line2D([], [], color=INK, lw=2.4, marker='+', ms=10, mew=2, label='true landscape (exact posterior; + its minimum on the plane)'),
         plt.Line2D([], [], color=BLUE, lw=1.5, ls='dashed', marker='o', ms=5, label='closed-form Ansatz (Gaussian on W × Gaussian on the readout given W)'),
         plt.Line2D([], [], color=RED, lw=1.6, marker='o', ms=5, label='single Gaussian over all weights'),
         plt.Line2D([], [], color=GREY, marker='*', ms=11, ls='', label='the sample the plane passes through')]
    hp = [p for p in P if p['base'] == a.base and p['kind'] == 'gauss_error'][0]; cp = [p for p in P if p['base'] == a.base and p['kind'] == 'control']
    w0 = hp['s'][-1] - hp['s'][0]; w1 = (cp[0]['s'][-1] - cp[0]['s'][0]) if cp else 0; hgt = hp['t'][-1] - hp['t'][0]
    u = min(.62, a.maxw / (w0 + w1)); nar = u < .5                                # inches per plotted unit: wide planes (colder cells) are scaled to fit --maxw
    fig, axs = plt.subplots(1, 2 if cp else 1, figsize=(u * (w0 + w1) + 2.6, u * hgt + 3.5), gridspec_kw=dict(width_ratios=[w0, w1] if cp else [1]), squeeze=False); axs = axs[0]
    panel(axs[0], hp); axs[0].set_title('plane chosen where the single Gaussian is furthest off\n(its centre is %.1f s.d. from the Ansatz\'s)' % hp['delta_sc_sd'], fontsize=9.5)
    axs[0].set_xlabel('\n'.join(textwrap.wrap('readout direction in which the single Gaussian\'s prediction of the readout, given this sample\'s incoming weights W, differs most from the Ansatz\'s (chosen separately for each sample)', 70)) + '\nunits: s.d. of the Ansatz\'s readout Gaussian at this W; 0 = its centre', fontsize=8.5)
    axs[0].set_ylabel('a random readout direction (same units)', fontsize=8.5)
    if cp:
        panel(axs[1], cp[0], two=nar); axs[1].set_title('control: two random\nreadout directions' if nar else 'control: two random readout directions', fontsize=9.5); axs[1].set_xlabel('a random readout direction\n(same units)', fontsize=8.5); axs[1].set_ylabel('a second random readout direction (same units)', fontsize=8.5)
    fig.legend(handles=H, loc='upper left', bbox_to_anchor=(.03, 1 - .85 / fig.get_figheight()), frameon=False, fontsize=8.8, ncol=2)
    fig.suptitle('One 2-D slice of the loss landscape through a typical low-loss model: truth, closed-form Ansatz, single Gaussian\n%s\nlevel sets 0.5, 2 and 4.5 nats above each curve\'s own minimum; incoming weights W and all other readout coordinates fixed at the sample\'s values' % cell, fontsize=10.5, x=.03, ha='left', y=.995)
    fig.subplots_adjust(top=1 - 2.0 / fig.get_figheight(), bottom=1.0 / fig.get_figheight(), left=.07, right=.98, wspace=.22); fig.savefig(f'{a.out}/hero_main.png', dpi=160); plt.close(fig)
    hs = [p for p in P if p['kind'] == 'gauss_error']; n = len(hs); wmax = max(p['s'][-1] - p['s'][0] for p in hs); nc = 2 if wmax < 14 else 1; nr = (n + nc - 1) // nc; u = min(.5, a.maxw / wmax)
    fig, axs = plt.subplots(nr, nc, figsize=(nc * (u * wmax + .9), nr * (u * hgt + 1.) + 2.2), squeeze=False)
    for k, ax in enumerate(axs.reshape(-1)):
        if k >= n: ax.axis('off'); continue
        panel(ax, hs[k], small=True); ax.set_title('sample from chain %s: Gaussian\'s centre %.1f s.d. off' % (hs[k]['base'][1:], hs[k]['delta_sc_sd']), fontsize=8.5)
    fig.legend(handles=H, loc='upper left', bbox_to_anchor=(.03, 1 - 1.0 / fig.get_figheight()), frameon=False, fontsize=8.5, ncol=2)
    fig.suptitle('\n'.join(textwrap.wrap('The same kind of plane through %d independent samples (one per Monte Carlo chain). %s. Horizontal: the readout direction where the single Gaussian is furthest off for that sample\'s W; vertical: a random readout direction; units: s.d. of the Ansatz\'s readout Gaussian.' % (n, cell[0].upper() + cell[1:]), 130)), fontsize=9.5, x=.03, ha='left', y=.995)
    fig.subplots_adjust(top=1 - 2.0 / fig.get_figheight(), bottom=.03, left=.05, right=.98, hspace=.22, wspace=.12); fig.savefig(f'{a.out}/hero_all.png', dpi=140); plt.close(fig)
    S = d['samples']; summ = dict(delta=[S[k]['delta_sc_sd'] for k in S], logN_diff=[S[k]['logN_sc_minus_logN_lin_at_sample'] for k in S], resid_gauss_dir=[S[k]['sample_resid']['gauss_error_dir'] for k in S],
                                  kl_sc=[p['kl_sc']['kl_exact_q'] for p in hs], kl_lin=[p['kl_lin']['kl_exact_q'] for p in hs], edge=[p['kl_sc']['exact_edge_mass'] for p in hs],
                                  control=[dict(base=p['base'], kl_sc=p['kl_sc']['kl_exact_q'], kl_lin=p['kl_lin']['kl_exact_q']) for p in P if p['kind'] == 'control'])
    json.dump(summ, open(f'{a.out}/hero_summary.json', 'w'), indent=1)
    f = lambda v: '%.3g ± %.2g (min %.3g, max %.3g)' % (np.mean(v), np.std(v, ddof=1) / len(v) ** .5, np.min(v), np.max(v))
    for k in ('delta', 'logN_diff', 'resid_gauss_dir', 'kl_sc', 'kl_lin', 'edge'): print(k, f(summ[k]))
    print('control', summ['control'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('json'); ap.add_argument('out'); ap.add_argument('--base', default='s0'); ap.add_argument('--maxw', type=float, default=12.5)
    ap.add_argument('--title-cell', default='last MLP block of TinyStories-1M without LayerNorm, true cross-entropy over 16,384 contexts, β = 3,000, main neighborhood (prior s.d. 0.010 per weight)')
    main(ap.parse_args())
