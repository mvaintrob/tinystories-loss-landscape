"""Pictures from the exact rescaling screens (q_screen.py). 17 Dec 2026, NOTEBOOK 15.74.
  q_plot_screen.py cell <prefix (…/screen)> <out dir> <title>      samples_<base>.png: every data set on the least Gaussian planes ('many samples')
                                                                    shape_<base>.png:   exact level sets against the best Gaussian for that slice and the local quadratic
  q_plot_screen.py grid <grid dir> <klq|mse> <out png> <title>      worst neuron at every (prior width, temperature), through the trained weights
Level sets at 0.5, 2 and 4.5 nats above each curve's own minimum on the plane (1, 2, 3 s.d. contours of a Gaussian).
"""
import json, math, os, sys, glob
import numpy as np, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q_plot import LV, C_EXACT, C_LIN, C_LAP, DS_STYLE, kl_grid, trap, window
nfmt = lambda n: f'{n:,}'


HIDE = 'gauss' in os.environ.get('QP_HIDE', '')


def planes(e, sgrid, st, j, lev=7., ns=181, nt=221):
    lo, hi = st['q001'][j], st['q999'][j]; pad = .2 * (hi - lo); sf = np.linspace(lo - pad, hi + pad, ns); ec = [np.interp(sf, sgrid, e[j, :, i]) for i in range(3)]
    tlo, thi = window(*ec, sf, lev); tp = .3 * (thi - tlo); tf = np.linspace(tlo - tp, thi + tp, nt); return sf, tf, np.meshgrid(sf, tf, indexing='ij')


def energy(e, sgrid, j, sf, T_): c = [np.interp(sf, sgrid, e[j, :, i]) for i in range(3)]; return c[0][:, None] + c[1][:, None] * T_ + .5 * c[2][:, None] * T_ ** 2


def gauss(st, j, S_, T_):
    ds, dt = S_ - st['mean_s'][j], T_ - st['mean_t'][j]; vs, vt, c = st['sd_s'][j] ** 2, st['sd_t'][j] ** 2, st['cov_st'][j]; det = vs * vt - c * c; return .5 * (vt * ds ** 2 - 2 * c * ds * dt + vs * dt ** 2) / det


def cell(prefix, out, title):
    os.makedirs(out, exist_ok=True); d = json.load(open(prefix + '.json')); sc = torch.load(prefix + '_screen.pt', map_location='cpu', weights_only=False); sgrid = sc['sgrid'].double().numpy(); n = d['dims']['n']; summ = {}
    dsh = [plt.Line2D([], [], color=c, lw=1.2, label=l) for k, (c, l) in DS_STYLE.items() if l and k in d['datasets']]
    for bn, dsd in sc['screen'].items():
        st = d['screen_stats'][bn]; ng = np.array(st['ng']); order = np.argsort(-ng); sel = list(order[:8]) + list(order[len(ng) // 2 - 2:len(ng) // 2 + 2]); lab = d['bases'][bn]['label']; E_ = {k: v['e'].double().numpy() for k, v in dsd.items()}; lq = d['bases'][bn]['local_quadratic']
        summ[bn] = dict(label=lab, ng_median=float(np.median(ng)), ng_p90=float(np.quantile(ng, .9)), ng_max=float(ng.max()), ng_argmax=int(ng.argmax()), n_above_0p05=int((ng > .05).sum()), n_above_0p5=int((ng > .5).sum()), bend_median=float(np.median(st['bend'])), bend_max=float(np.max(st['bend'])),
                        sd_s_median=float(np.median(st['sd_s'])), ng_by_dataset={k: dict(median=float(np.median(v)), max=float(np.max(v))) for k, v in d.get('screen_ng', {}).get(bn, {}).items()}, U=d['bases'][bn]['U'], beta_loss=d['bases'][bn]['beta_loss'])
        # shape: exact against the best Gaussian for the slice and the second-order expansion at the point
        fx = d['args'].get('dir', 'sample') == 'trained'; XL = "s: incoming weights of the neuron\nmoved by s × its trained incoming weights" if fx else 's: incoming weights of the neuron × (1 + s)'; YL = "t: readout weights of the neuron\nmoved by t × its trained readout weights" if fx else 't: readout weights of the neuron × (1 + t)'
        fig, axs = plt.subplots(3, 4, figsize=(13, 9.8)); kls = []
        for ax, j in zip(axs.flat, sel):
            sf, tf, (S_, T_) = planes(E_['cell'], sgrid, st, j); E = energy(E_['cell'], sgrid, j, sf, T_); G = gauss(st, j, S_, T_); Lq = lq['g_s'][j] * S_ + lq['g_t'][j] * T_ + .5 * (lq['ss'][j] * S_ ** 2 + 2 * lq['st'][j] * S_ * T_ + lq['tt'][j] * T_ ** 2)
            ax.contour(sf, tf, (Lq - Lq.min()).T, levels=LV, colors=[C_LAP], linestyles=':', linewidths=1.6); ax.contour(sf, tf, (G - G.min()).T, levels=LV, colors=[C_LIN], linewidths=1.2); ax.contour(sf, tf, (E - E.min()).T, levels=LV, colors=[C_EXACT], linewidths=1.8)
            ws, wt = trap(sf), trap(tf); kq = kl_grid(E, Lq, ws, wt) if (lq['ss'][j] * lq['tt'][j] - lq['st'][j] ** 2 > 0 and lq['tt'][j] > 0) else float('nan'); kls.append(kq); ax.plot(0, 0, marker='+', color='k', ms=7)
            ax.set_title('neuron %d: non-Gaussianity %.3f nats, bend %.1f widths\nKL(exact ‖ local quadratic) %.2f' % (j, ng[j], st['bend'][j], kq), fontsize=7.5); ax.tick_params(labelsize=7)
        for ax in axs[-1]: ax.set_xlabel(XL, fontsize=8)
        for ax in axs[:, 0]: ax.set_ylabel(YL, fontsize=8)
        fig.legend(handles=[plt.Line2D([], [], color=C_EXACT, lw=1.8, label='exact posterior on the plane (%s contexts)' % nfmt(n)), plt.Line2D([], [], color=C_LIN, lw=1.3, label='best Gaussian for this slice (same mean and covariance)'),
                            plt.Line2D([], [], color=C_LAP, lw=1.7, ls=':', label='second-order expansion at the point marked + (%s)' % ('= Laplace at the trained weights' if bn == 'tw' else 'the sample'))], loc='lower center', ncol=3, fontsize=8, frameon=False)
        fig.suptitle('%s\nSingle-neuron planes through %s; everything else held fixed.\nTop two rows: the 8 least Gaussian of 256 neurons. Bottom row: 4 median neurons.' % (title, lab), fontsize=9.5); fig.tight_layout(rect=(0, .04, 1, .92)); fig.savefig(f'{out}/shape_{bn}.png', dpi=150); plt.close(fig)
        summ[bn]['kl_exact_vs_local_quadratic_shown'] = [None if x != x else round(x, 4) for x in kls]; summ[bn]['shown_neurons'] = [int(j) for j in sel]
        if len(dsd) < 2: continue
        fig, axs = plt.subplots(3, 4, figsize=(13, 9.8)); dm = []
        for ax, j in zip(axs.flat, sel):
            sf, tf, (S_, T_) = planes(E_['cell'], sgrid, st, j); Es = {}
            for nm in ('n1024', 'n4096', 'n16384', 'alt', 'pop', 'cell'):
                if nm in E_: Es[nm] = energy(E_[nm], sgrid, j, sf, T_); ax.contour(sf, tf, (Es[nm] - Es[nm].min()).T, levels=LV, colors=[DS_STYLE[nm][0]], linewidths=1.8 if nm == 'cell' else 1.)
            ws, wt = trap(sf), trap(tf); kk = {nm: kl_grid(Es['cell'], E, ws, wt) for nm, E in Es.items() if nm != 'cell'}; dm.append(kk)
            ax.set_title('neuron %d: non-Gaussianity %.3f nats\nKL from the cell: 1,024: %.3f; other 65,536: %.4f\n262,144: %.5f' % (j, ng[j], kk.get('n1024', float('nan')), kk.get('alt', float('nan')), kk.get('pop', float('nan'))), fontsize=7); ax.tick_params(labelsize=7)
        for ax in axs[-1]: ax.set_xlabel(XL, fontsize=8)
        for ax in axs[:, 0]: ax.set_ylabel(YL, fontsize=8)
        fig.legend(handles=[plt.Line2D([], [], color=C_EXACT, lw=1.8, label='%s contexts (the cell)' % nfmt(n))] + dsh, loc='lower center', ncol=6, fontsize=8, frameon=False, title='Title numbers: KL(slice from the cell ‖ slice from the other sample of contexts), nats', title_fontsize=8)
        fig.suptitle('%s\nThe same loss on different samples of contexts: single-neuron planes through %s.\nTop two rows: the 8 least Gaussian of 256 neurons. Bottom row: 4 median neurons.' % (title, lab), fontsize=9.5); fig.tight_layout(rect=(0, .04, 1, .92)); fig.savefig(f'{out}/samples_{bn}.png', dpi=150); plt.close(fig)
        summ[bn]['kl_cell_vs_other_shown'] = {k: dict(median=float(np.median([x[k] for x in dm])), max=float(np.max([x[k] for x in dm]))) for k in dm[0]}
    json.dump(summ, open(f'{out}/screen_summary.json', 'w'), indent=1); print(json.dumps({b: {k: v for k, v in s.items() if k not in ('kl_exact_vs_local_quadratic_shown', 'shown_neurons')} for b, s in summ.items()}))


def grid(gdir, loss, outpng, title):
    fs = sorted(glob.glob(f'{gdir}/q{loss}_b*_g*.json')); cells = {}
    for f in fs:
        d = json.load(open(f)); cells[(d['args']['gamma'], d['args']['beta'])] = (d, f.replace('.json', '_screen.pt'))
    gs = sorted({k[0] for k in cells}, reverse=True); bs = sorted({k[1] for k in cells}); fig, axs = plt.subplots(len(gs), len(bs), figsize=(3.5 * len(bs), 3.4 * len(gs) + 1.), squeeze=False); table = {}
    for i, ga in enumerate(gs):
        for k, b in enumerate(bs):
            ax = axs[i][k]
            if (ga, b) not in cells: ax.axis('off'); continue
            d, sf_ = cells[(ga, b)]; sc = torch.load(sf_, map_location='cpu', weights_only=False); sgrid = sc['sgrid'].double().numpy(); e = sc['screen']['tw']['cell']['e'].double().numpy(); st = d['screen_stats']['tw']; ng = np.array(st['ng']); j = int(ng.argmax()); lq = d['bases']['tw']['local_quadratic']
            sf, tf, (S_, T_) = planes(e, sgrid, st, j); E = energy(e, sgrid, j, sf, T_); G = gauss(st, j, S_, T_); Lq = .5 * (lq['ss'][j] * S_ ** 2 + 2 * lq['st'][j] * S_ * T_ + lq['tt'][j] * T_ ** 2)
            if not HIDE: ax.contour(sf, tf, (Lq - Lq.min()).T, levels=LV, colors=[C_LAP], linestyles=':', linewidths=1.6); ax.contour(sf, tf, (G - G.min()).T, levels=LV, colors=[C_LIN], linewidths=1.2)
            ax.contour(sf, tf, (E - E.min()).T, levels=LV, colors=[C_EXACT], linewidths=1.8); ax.tick_params(labelsize=7)
            table['g%g_b%g' % (ga, b)] = dict(ng_median=float(np.median(ng)), ng_max=float(ng.max()), worst=j, n_above_0p05=int((ng > .05).sum()), n_above_0p5=int((ng > .5).sum()), bend_median=float(np.median(st['bend'])), bend_max=float(np.max(st['bend'])), sd_s_median=float(np.median(st['sd_s'])), edge_max=float(np.max(st['edge_mass'])))
            ax.set_title('prior s.d. %.3g, β = %s\nnon-Gaussianity: median %.3f, worst %.2f (neuron %d)\nneurons above 0.05 nats: %d of 256' % (ga ** -.5, nfmt(int(b)), max(0., np.median(ng)), max(0., ng.max()), j, (ng > .05).sum()), fontsize=7.5)
            if i == len(gs) - 1: ax.set_xlabel('s: incoming weights × (1 + s)', fontsize=8)
            if k == 0: ax.set_ylabel('t: readout weights × (1 + t)', fontsize=8)
    fig.legend(handles=[plt.Line2D([], [], color=C_EXACT, lw=1.8, label='exact posterior on the plane: 0.5, 2 and 4.5 nats above its minimum')] if HIDE else [plt.Line2D([], [], color=C_EXACT, lw=1.8, label='exact posterior on the plane'), plt.Line2D([], [], color=C_LIN, lw=1.3, label='best Gaussian for this slice (same mean and covariance)'), plt.Line2D([], [], color=C_LAP, lw=1.7, ls=':', label='Laplace: second-order expansion at the trained weights')],
               loc='lower center', ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle('%s\nThe least Gaussian of 256 single-neuron rescaling planes through the trained weights, by prior width (rows) and temperature (columns)' % title, fontsize=10); fig.tight_layout(rect=(0, .035, 1, .95)); fig.savefig(outpng, dpi=150); plt.close(fig)
    json.dump(table, open(outpng.replace('.png', '.json'), 'w'), indent=1); print(json.dumps(table))


if __name__ == '__main__':
    if sys.argv[1] == 'cell': cell(*sys.argv[2:5])
    else: grid(*sys.argv[2:6])
