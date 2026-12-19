"""Pictures for the quadratic-loss cells (q_slices.py output). 17 Dec 2026, NOTEBOOK 15.74.
  q_plot.py <dir with <q>.json and <q>_screen.pt> <q name, e.g. dense0> <out dir> [title]
Writes: <out>/rescale_<base>.png   worst and median single-neuron rescaling planes: exact level sets, other samples, Ansatz, single Gaussian, Laplace
        <out>/samples_<base>.png   'many samples' gallery: exact level sets of the 12 least Gaussian rescaling planes for every data set
        <out>/generic.png          planes through typical points (random / stiff / centre-to-sample W direction x readout response)
        <out>/summary.json         slice KLs per panel and screen statistics
Level sets are at 0.5, 2 and 4.5 nats above each curve's own minimum on the plane (the 1, 2, 3 s.d. contours of a Gaussian).
"""
import json, math, os, sys
import numpy as np, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

LV = [.5, 2., 4.5]
C_EXACT = '#1a1a1a'; C_ANS = '#1f6fb4'; C_LIN = '#c8452c'; C_LAP = '#d8961e'; C_NNGP = '#5a9a4a'
DS_STYLE = dict(n1024=('#c9b8e8', '1,024 contexts'), n4096=('#a58bd6', '4,096'), n16384=('#7a5cc0', '16,384'), cell=(C_EXACT, None), alt=('#2aa198', 'another 65,536'), pop=('#e07b39', 'another 262,144'))


def kl_grid(E, Q, ws, wt):
    """KL(p || q) for densities exp(-E), exp(-Q) on a grid with node weights ws x wt."""
    w = ws[:, None] * wt[None, :]; lp = -(E - E.min()); lq = -(Q - Q.min()); p = np.exp(lp) * w; Zp = p.sum(); p /= Zp; Zq = (np.exp(lq) * w).sum()
    return float((p * (lp - math.log(Zp) - lq + math.log(Zq))).sum())


def trap(x):
    w = np.empty_like(x); w[1:-1] = .5 * (x[2:] - x[:-2]); w[0] = .5 * (x[1] - x[0]); w[-1] = .5 * (x[-1] - x[-2]); return w


def curves(p, sf, tf, cell_e=None):
    """All curves of one panel on the fine grid sf x tf. cell_e: (e0, e1, e2) on sf for the exact energy if known analytically (screen)."""
    s = np.array(p['s']); r = {k: np.array(v) for k, v in p['rec'].items()}; out = {}
    ip = lambda y: np.interp(sf, s, y) if len(s) < 4 else np.polyval(np.polyfit(s, y, min(6, len(s) - 1)), sf)       # smooth per-s quantities: low-order polynomial through the solve points
    S_, T_ = np.meshgrid(sf, tf, indexing='ij')
    if cell_e is None: e0 = ip(r['S'] - r['hl'] + r['q0']); e1 = ip(r['q1']); e2 = ip(r['q2'])
    else: e0, e1, e2 = cell_e
    E = e0[:, None] + e1[:, None] * T_ + .5 * e2[:, None] * T_ ** 2; out['exact'] = E
    nq = p['nlq']; nl = nq['ld'] + .5 * (nq['n00'] + 2 * sf * nq['n0s'] + sf ** 2 * nq['nss'])
    V = ip(r['S'] - r['nlq']); Vn = ip(r['S'] - r['pw']); out['ansatz'] = E - V[:, None]; out['nngp'] = E - Vn[:, None]
    L = p['lin']; out['lin'] = nl[:, None] + .5 * (L['a00'] + 2 * S_ * L['a0s'] + 2 * T_ * L['a0t'] + S_ ** 2 * L['ass'] + 2 * S_ * T_ * L['ast'] + T_ ** 2 * L['att'])
    A = p['lap']; out['laplace'] = .5 * (A['c00'] + 2 * S_ * A['c0s'] + 2 * T_ * A['c0t'] + S_ ** 2 * A['css'] + 2 * S_ * T_ * A['cst'] + T_ ** 2 * A['ctt'])
    for nm, dd in p['data'].items():
        if nm != 'cell': out['data:' + nm] = ip(np.array(dd['e0']))[:, None] + ip(np.array(dd['e1']))[:, None] * T_ + .5 * ip(np.array(dd['e2']))[:, None] * T_ ** 2
    return out, V


def window(e0, e1, e2, sf, lev=7.):
    """t range covering the exact slice up to `lev` nats above its minimum."""
    ts = -e1 / e2; f = e0 - e1 ** 2 / (2 * e2); f = f - f.min(); ok = f < lev
    if not ok.any(): ok = f <= f.min() + 1e-9
    wd = np.sqrt(2 * np.maximum(lev - f[ok], 0.) / e2[ok]); return float((ts[ok] - wd).min()), float((ts[ok] + wd).max())


def draw(ax, sf, tf, cs, which, lw=1.4):
    sty = dict(exact=(C_EXACT, '-', lw + .3), ansatz=(C_ANS, '--', lw), lin=(C_LIN, '-', lw), laplace=(C_LAP, ':', lw + .2), nngp=(C_NNGP, '-.', lw - .3))
    for k in which:
        if k.startswith('data:'):
            col = DS_STYLE[k[5:]][0]; ax.contour(sf, tf, (cs[k] - cs[k].min()).T, levels=LV, colors=[col], linewidths=.9)
        else:
            col, ls, w = sty[k]; ax.contour(sf, tf, (cs[k] - cs[k].min()).T, levels=LV, colors=[col], linestyles=ls, linewidths=w)


def main(src, q, out, title=''):
    os.makedirs(out, exist_ok=True); d = json.load(open(f'{src}/{q}.json')); sc = torch.load(f'{src}/{q}_screen.pt', map_location='cpu', weights_only=False) if os.path.exists(f'{src}/{q}_screen.pt') else None
    summ = dict(title=title, panels=[], screen={}); sgrid = sc['sgrid'].numpy() if sc else None
    handles = [plt.Line2D([], [], color=C_EXACT, lw=1.8, label='exact posterior (this loss, 65,498 contexts)'), plt.Line2D([], [], color=C_ANS, lw=1.5, ls='--', label='Ansatz: Gaussian on W × exact readout'),
               plt.Line2D([], [], color=C_LIN, lw=1.5, label='single Gaussian (same W Gaussian, readout centre linear in W)'), plt.Line2D([], [], color=C_LAP, lw=1.7, ls=':', label='Laplace: second-order expansion at the trained weights')]
    dsh = [plt.Line2D([], [], color=c, lw=1.2, label=l) for k, (c, l) in DS_STYLE.items() if l and k in d['datasets']]

    def one(ax, p, with_data=True, with_approx=True):
        s = np.array(p['s']); sf = np.linspace(s[0], s[-1], 161); cell_e = None
        if p['kind'] == 'rescale' and sc is not None and p.get('dir') != 'trained':
            e = sc['screen'][p['base']]['cell']['e'][p['neuron']].double().numpy(); cell_e = tuple(np.interp(sf, sgrid, e[:, i]) for i in range(3))
        r = {k: np.array(v) for k, v in p['rec'].items()}
        e0c = np.interp(sf, s, r['S'] - r['hl'] + r['q0']) if cell_e is None else cell_e[0]; e1c = np.interp(sf, s, r['q1']) if cell_e is None else cell_e[1]; e2c = np.interp(sf, s, r['q2']) if cell_e is None else cell_e[2]
        lo, hi = window(e0c, e1c, e2c, sf); pad = .35 * (hi - lo); tf = np.linspace(lo - pad, hi + pad, 201); cs, V = curves(p, sf, tf, cell_e)
        which = ([k for k in cs if k.startswith('data:')] if with_data else []) + (['laplace', 'lin', 'ansatz'] if with_approx else []) + ['exact']; draw(ax, sf, tf, cs, which)
        ws, wt = trap(sf), trap(tf); kl = {k: kl_grid(cs['exact'], cs[k], ws, wt) for k in cs if k != 'exact'}
        ts = -e1c / e2c; ax.plot(sf, ts, color=C_EXACT, lw=.6, alpha=.5)
        ax.set_xlim(sf[0], sf[-1]); ax.set_ylim(tf[0], tf[-1]); ax.tick_params(labelsize=7)
        return kl, float(V.max() - V.min())

    # ---- rescaling planes, per base
    for bn in sorted({p['base'] for p in d['panels'] if p['kind'] == 'rescale'}):
        ps = [p for p in d['panels'] if p['kind'] == 'rescale' and p['base'] == bn]; k = len(ps); fig, axs = plt.subplots(1, k, figsize=(3.5 * k, 4.3), squeeze=False)
        for ax, p in zip(axs[0], ps):
            kl, dV = one(ax, p); summ['panels'].append(dict(kind='rescale', base=bn, tag=p['tag'], neuron=p['neuron'], ng=p['ng'], bend=p['bend'], slice_kl=kl, V_range=dV))
            fixed = p.get('dir') == 'trained'; ngl = ('non-Gaussianity of the slice %.3f nats' % max(0., p['ng'])) if p.get('ng') is not None else ('at the trained weights this plane is %.3f nats from Gaussian' % max(0., p.get('ng_at_trained', 0.)))
            ax.set_title('neuron %d (%s)\n%s\nslice KL: Ansatz %.3f, single Gaussian %.2f, Laplace %.2f' % (p['neuron'], p['tag'], ngl, kl['ansatz'], kl['lin'], kl['laplace']), fontsize=7.5)
            ax.set_xlabel('s: incoming weights + s × the trained incoming weights' if fixed else 's: incoming weights of the neuron × (1 + s)', fontsize=7.5)
            if fixed: ax.plot([0], [0], marker='+', color='k', ms=9, mew=1.6)
        axs[0][0].set_ylabel('t: readout weights + t × the trained readout weights' if ps[0].get('dir') == 'trained' else 't: readout weights of the same neuron × (1 + t)', fontsize=8)
        fig.legend(handles=handles + dsh, loc='lower center', ncol=3, fontsize=7.5, frameon=False); fig.suptitle('%s\nSingle-neuron planes through %s%s; everything else held fixed' % (title, ps[0]['base_label'], ' (+), along the neuron\'s trained incoming and readout weights' if ps[0].get('dir') == 'trained' else ', rescaling the neuron'), fontsize=9)
        fig.tight_layout(rect=(0, .13, 1, .93)); fig.savefig(f'{out}/rescale_{bn}.png', dpi=170); plt.close(fig)

    # ---- generic planes
    ps = [p for p in d['panels'] if p['kind'] == 'generic' and p['tag'] in ('rand', 'stiff')]                   # the centre-to-point planes are not drawn: the point is ~130 s.d. up the tail of that slice (NOTEBOOK 15.74f); see q_plot_path.py
    if ps:
        bs = sorted({p['base'] for p in ps}); tags = []; [tags.append(p['tag']) for p in ps if p['tag'] not in tags]; fig, axs = plt.subplots(len(bs), len(tags), figsize=(max(3.6, 14.4 / len(tags) if len(tags) < 4 else 3.6) * len(tags) if len(tags) > 2 else 11., 3.9 * len(bs) + 1.3), squeeze=False)
        nice = dict(rand='random W direction', stiff='most data-constrained W direction', cs='W: centre of the fitted Gaussian → this point', csmis='W: centre → this point')
        for i, bn in enumerate(bs):
            for j, tg in enumerate(tags):
                ax = axs[i][j]; pp = [p for p in ps if p['base'] == bn and p['tag'] == tg]
                if not pp: ax.axis('off'); continue
                p = pp[0]; kl, dV = one(ax, p); summ['panels'].append(dict(kind='generic', base=bn, tag=tg, slice_kl=kl, V_range=dV, response_size=p.get('response_size')))
                ax.set_title('slice KL: Ansatz %.3f, single Gaussian %.2f, Laplace %.2f' % (kl['ansatz'], kl['lin'], kl['laplace']), fontsize=7.5)
                ax.set_xlabel(nice[tg] + '\n(s.d. of the fitted W Gaussian)', fontsize=7.5)
                ax.set_ylabel(('readout: from the true conditional centre\ntowards the single Gaussian\'s centre' if tg == 'csmis' else 'readout: direction in which the conditional\ncentre moves with this W direction') + ' (conditional s.d.)' + ('\n[%s]' % p['base_label'] if j == 0 else ''), fontsize=7)
        fig.legend(handles=handles + dsh, loc='lower center', ncol=2 if len(tags) < 3 else 3, fontsize=7.5, frameon=False); fig.suptitle('%s\nPlanes through typical points: one W direction × one readout direction' % title, fontsize=9)
        fig.tight_layout(rect=(0, (.1 if len(bs) > 1 else .16) + (.04 if len(tags) < 3 else 0), 1, .94)); fig.savefig(f'{out}/generic.png', dpi=170); plt.close(fig)

    # ---- many-samples gallery from the screen: 12 least Gaussian rescaling planes, every data set
    if sc is not None:
        for bn, dsd in sc['screen'].items():
            st = d['screen_stats'][bn]; ng = np.array(st['ng']); summ['screen'][bn] = dict(ng_median=float(np.median(ng)), ng_p90=float(np.quantile(ng, .9)), ng_max=float(ng.max()), ng_argmax=int(ng.argmax()), bend_median=float(np.median(st['bend'])), bend_max=float(np.max(st['bend'])),
                                                                                           sd_s_median=float(np.median(st['sd_s'])), n_ng_above_0p05=int((ng > .05).sum()), n_ng_above_0p5=int((ng > .5).sum()), ng_by_dataset={k: dict(median=float(np.median(v)), max=float(np.max(v))) for k, v in d.get('screen_ng', {}).get(bn, {}).items()})
            if len(dsd) < 2 or bn != 'tw': continue                                                           # through samples the screen's directions depend on the sample: not drawn (15.74b)
            order = np.argsort(-ng); sel = list(order[:8]) + list(order[len(ng) // 2 - 2:len(ng) // 2 + 2]); fig, axs = plt.subplots(3, 4, figsize=(13, 9.6)); dmax = []
            for ax, j in zip(axs.flat, sel):
                lo, hi = st['q001'][j], st['q999'][j]; pad = .2 * (hi - lo); sf = np.linspace(lo - pad, hi + pad, 161); ec = [np.interp(sf, sgrid, dsd['cell']['e'][j, :, i].double().numpy()) for i in range(3)]
                tlo, thi = window(*ec, sf); tp = .3 * (thi - tlo); tf = np.linspace(tlo - tp, thi + tp, 201); S_, T_ = np.meshgrid(sf, tf, indexing='ij'); Es = {}
                for nm in ('n1024', 'n4096', 'n16384', 'alt', 'pop', 'cell'):
                    if nm not in dsd: continue
                    e = [np.interp(sf, sgrid, dsd[nm]['e'][j, :, i].double().numpy()) for i in range(3)]; E = e[0][:, None] + e[1][:, None] * T_ + .5 * e[2][:, None] * T_ ** 2; Es[nm] = E
                    ax.contour(sf, tf, (E - E.min()).T, levels=LV, colors=[DS_STYLE[nm][0]], linewidths=1.7 if nm == 'cell' else 1.)
                ws, wt = trap(sf), trap(tf); kk = {nm: kl_grid(Es['cell'], E, ws, wt) for nm, E in Es.items() if nm != 'cell'}; dmax.append(kk)
                ax.set_title('neuron %d: non-Gaussianity %.3f nats\nKL to other samples: %s' % (j, max(0., ng[j]), ', '.join('%s: %.3f' % (DS_STYLE[k][1].split(' ')[-1 if k in ('alt', 'pop') else 0], v) for k, v in kk.items() if k in ('n16384', 'alt', 'pop'))), fontsize=6.6); ax.tick_params(labelsize=7)
            for ax in axs[-1]: ax.set_xlabel('s: incoming weights × (1 + s)', fontsize=8)
            for ax in axs[:, 0]: ax.set_ylabel('t: readout weights × (1 + t)', fontsize=8)
            fig.legend(handles=[plt.Line2D([], [], color=C_EXACT, lw=1.8, label='exact posterior, 65,498 contexts')] + dsh, loc='lower center', ncol=6, fontsize=8, frameon=False)
            fig.suptitle('%s\nSame loss on different samples of contexts: single-neuron rescaling planes through %s\nTop two rows: the 8 least Gaussian of 256 neurons. Bottom row: 4 median neurons.' % (title, d['bases'][bn]['label']), fontsize=9.5)
            fig.tight_layout(rect=(0, .05, 1, .92)); fig.savefig(f'{out}/samples_{bn}.png', dpi=160); plt.close(fig)
            summ['screen'][bn]['kl_cell_vs_other_shown'] = {k: dict(median=float(np.median([x[k] for x in dmax if k in x])), max=float(np.max([x[k] for x in dmax if k in x]))) for k in ('n1024', 'n4096', 'n16384', 'alt', 'pop') if any(k in x for x in dmax)}
    if 'score' in d: summ['score'] = {k: {x: v[x] for x in ('J', 'J_se', 'KL_q_p', 'KL_p_q', 'EqV', 'EpV', 'EpV_trained_start', 'EpV_prior_start', 'half_var_q')} for k, v in d['score']['q'].items()}; summ['score']['complexity_from_F_bar'] = d['score'].get('complexity_from_F_bar'); summ['score']['beta_loss_mean'] = d['score']['posterior']['beta_loss_mean']
    summ['bases'] = d['bases']; summ['W_var_quantiles'] = d.get('W_var_quantiles'); summ['centre'] = d.get('centre'); json.dump(summ, open(f'{out}/summary.json', 'w'), indent=1); print('plots in', out)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else '')
