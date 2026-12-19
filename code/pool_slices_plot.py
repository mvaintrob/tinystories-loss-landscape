"""Population ("infinite-context") planes from ansatz_slices.py --scan (numpy, scipy, matplotlib).

Exact energy on a plane with the mean CE over the first n pool contexts:  U_n = prior + beta * cum_n / n  (cumulative CE sums stored per grid point).
  <prefix>_stab.png   : per plane, the 2-nat level set (a Gaussian's 2 s.d. contour) and the minimum of the exact slice for increasing n.
  <prefix>_conv.png   : slice KL(all contexts || first n) and displacement of the minimum against n, with disjoint blocks of 262,144.
  <prefix>_ansatz.png : exact at all pool contexts against the Ansatz (with --ansatz: runs whose panels carry Q on the same planes).
  <prefix>_summary.json
The largest prefix shares its data with the smaller ones: for a 1/n law, KL(all || first n) = c (1/n - 1/N), so c / N estimates the distance from
the full pool to the population limit (printed per plane).
Usage: pool_slices_plot.py <out prefix> <title> --scan a.json [b.json ...] [--ansatz c.json ...] [--alabel "..."]
"""
import argparse, json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ansatz_slices_plot as AP                                       # plain-language descriptions of the directions (labels, SH, UNIT)
from scipy.interpolate import RectBivariateSpline
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
INK, BLUE, ORANGE, GREY = '#191919', '#257de0', '#f47230', '#666666'
RAMP = ['#84b9f3', '#519ced', '#257de0', '#1757ac', '#0e3d7e']                      # one hue, light -> dark (ordinal: number of contexts)
CAT = dict(shift='#257de0', stiff='#f47230', rand='#00b894', rel='#f2a600', rr='#ee7fac')
SHORT = dict(shift='trained weights → centre', stiff='most data-constrained', rand='random', rel='random, data-constrained subspace', rr='readout only')
LEV = [.5, 2., 4.5]
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#999999', 'axes.linewidth': .8, 'axes.titlesize': 9.5, 'axes.labelcolor': INK, 'xtick.color': GREY, 'ytick.color': GREY})


def fine(s, t, Z, n=121):
    sf = np.linspace(s[0], s[-1], n); tf = np.linspace(t[0], t[-1], n); return sf, tf, RectBivariateSpline(s, t, np.asarray(Z), kx=min(3, len(s) - 1), ky=min(3, len(t) - 1))(sf, tf)


def dens(U): p = np.exp(-(U - U.min())); return p / p.sum()


def kl(P, Q): p, q = dens(P), dens(Q); return float((p * (np.log(p + 1e-300) - np.log(q + 1e-300))).sum())


def edge(P): w = dens(P); return float(w[0].sum() + w[-1].sum() + w[1:-1, 0].sum() + w[1:-1, -1].sum())


def argmin2(sf, tf, U):
    """Sub-grid minimum: quadratic fit to the 5 x 5 neighbourhood of the grid minimum."""
    i, j = np.unravel_index(U.argmin(), U.shape); i = min(max(i, 2), len(sf) - 3); j = min(max(j, 2), len(tf) - 3); S_, T_ = np.meshgrid(sf[i - 2:i + 3], tf[j - 2:j + 3], indexing='ij')
    A = np.stack([np.ones(25), S_.ravel(), T_.ravel(), S_.ravel() ** 2, S_.ravel() * T_.ravel(), T_.ravel() ** 2], 1); c = np.linalg.lstsq(A, U[i - 2:i + 3, j - 2:j + 3].ravel(), rcond=None)[0]
    x = np.linalg.solve(np.array([[2 * c[3], c[4]], [c[4], 2 * c[5]]]), -c[1:3]); return float(np.clip(x[0], sf[0], sf[-1])), float(np.clip(x[1], tf[0], tf[-1]))


def wrap(s, n=44):
    w, line, out = s.split(), '', []
    for x in w:
        if len(line) + len(x) + 1 > n: out.append(line); line = x
        else: line = (line + ' ' + x).strip()
    return '\n'.join(out + [line])


def key(p): return (p['base'], p.get('wdir') or 'rr:' + p['xlabel'])


def load(files):
    P = {}; meta = None
    for f in files:
        d = json.load(open(f)); meta = meta or d
        for p in d['panels']: p['_beta'] = d['args']['beta']; p['_bnd'] = d.get('scan_bounds'); p['_n'] = d['args']['n']; p['_file'] = f; P[key(p)] = p
    return P, meta


def energies(p):
    """{n: fine-grid energy}, for the stored prefixes; and disjoint blocks {(lo, hi): energy}."""
    s, t = np.array(p['s']), np.array(p['t']); pri = np.array(p['prior']); cum = np.array(p['cum']); bnd = p['_bnd']; be = p['_beta']; out = {}; blk = {}
    for k, n in enumerate(bnd): sf, tf, out[n] = fine(s, t, pri + be * cum[k] / n)
    for k in range(1, len(bnd)):
        if bnd[k] - bnd[k - 1] == 262144: blk[(bnd[k - 1], bnd[k])] = fine(s, t, pri + be * (cum[k] - cum[k - 1]) / 262144)[2]
    if 262144 in bnd: blk[(0, 262144)] = out[262144]
    return sf, tf, out, blk


def fmt(n): return '{:,}'.format(n)


def wtitle(p):
    b = p['base_label'].replace('posterior sample', 'through a sample of the all-contexts\nposterior')
    if p['kind'] == 'W_readout': return b + '\nincoming weights: %s\n× the readout direction coupled to them' % AP.SH.get(AP.wname(p), AP.wname(p))
    return b + '\ntwo readout directions, incoming weights fixed\nat the sample'


FOOT_STAB = ('How to read. Each panel is a 2-D plane through one sample of the posterior that uses all 2,019,726 contexts (grey star); the other 33,022 coordinates are held at that sample. '
             'On that fixed plane the exact posterior is recomputed with the mean loss taken over only the first n contexts, for growing n: each curve is the level set 2 nats above that posterior\'s minimum on the plane '
             '(a Gaussian\'s 2 s.d. contour) and each dot is its minimum; black is all contexts. Where the blue curves have reached the black one, adding contexts no longer changes the posterior on that plane. '
             'The box lists the KL divergence, on the plane, between the all-contexts density and the first-n density.')
FOOT_ANS = ('How to read. Same planes as the stabilization figure. Black: exact posterior with all 2,019,726 contexts. Grey: exact posterior with only the contexts the Ansatz\'s readout step was solved on, '
            'which separates finite-sample error from Ansatz error. Blue and orange: the two forms of the Ansatz. Level sets 0.5, 2 and 4.5 nats above each density\'s own minimum (a Gaussian\'s 1, 2, 3 s.d. contours); '
            'numbers are KL divergences between densities restricted to the plane.')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('pre'); ap.add_argument('title'); ap.add_argument('--scan', nargs='+', required=True); ap.add_argument('--ansatz', nargs='*', default=[])
    ap.add_argument('--show', default='4096,16384,65536,262144,1048576'); ap.add_argument('--alabel', default='full Ansatz (Newton + self-consistent)'); a = ap.parse_args()
    P, meta = load(a.scan); bnd = meta['scan_bounds']; N = bnd[-1]; show = [n for n in (int(x) for x in a.show.split(',')) if n in bnd and n < N]; be = meta['args']['beta']
    bases = list(dict.fromkeys(k[0] for k in P)); cols = list(dict.fromkeys(k[1] for k in P)); summ = dict(bounds=bnd, planes=[]); EN = {k: energies(p) for k, p in P.items()}
    kind = lambda c: 'rr' if c.startswith('rr:') else c.rstrip('0123456789')
    ttl = lambda p, c: ('W: ' + SHORT.get(kind(c), c)) if p['kind'] == 'W_readout' else 'readout only, W fixed'

    # ---- (A) level sets against n
    fig, axs = plt.subplots(len(bases), len(cols), figsize=(4.6 * len(cols), 5.9 * len(bases) + 2.2), squeeze=False)
    for r, b in enumerate(bases):
        for c, cn in enumerate(cols):
            ax = axs[r][c]; p = P.get((b, cn))
            if p is None: ax.axis('off'); continue
            sf, tf, U, blk = EN[(b, cn)]; S_, T_ = np.meshgrid(sf, tf, indexing='ij'); ref = U[N]; mins = []; row = dict(base=b, plane=cn, kind=p['kind'], response_size=p.get('response_size'), per_n={}, blocks=[])
            for n, col in zip(show, RAMP[-len(show):]):
                u = U[n]; ax.contour(S_, T_, u - u.min(), levels=[2.], colors=[col], linewidths=1.4); m = argmin2(sf, tf, u); mins.append(m); ax.plot(*m, marker='o', color=col, ms=5.5, mec='white', mew=.9, zorder=5)
            ax.contour(S_, T_, ref - ref.min(), levels=[2.], colors=[INK], linewidths=2.3); m0 = argmin2(sf, tf, ref); ax.plot(*m0, marker='+', color=INK, ms=12, mew=2.3, zorder=6)
            ax.plot([m[0] for m in mins] + [m0[0]], [m[1] for m in mins] + [m0[1]], color=GREY, lw=.7, zorder=4)
            for n in bnd[:-1]: m = argmin2(sf, tf, U[n]); row['per_n'][n] = dict(kl_all_n=kl(ref, U[n]), kl_n_all=kl(U[n], ref), shift=float(np.hypot(m[0] - m0[0], m[1] - m0[1])), edge=edge(U[n]))
            for (lo, hi), u in sorted(blk.items()): m = argmin2(sf, tf, u); row['blocks'].append(dict(lo=lo, hi=hi, kl_all_block=kl(ref, u), shift=float(np.hypot(m[0] - m0[0], m[1] - m0[1]))))
            big = [n for n in bnd[:-1] if n >= 65536]; row['c_fit'] = float(np.mean([row['per_n'][n]['kl_all_n'] / (1. / n - 1. / N) for n in big])); row['kl_population_to_all_estimate'] = row['c_fit'] / N; row['edge_all'] = edge(ref); summ['planes'].append(row)
            ax.plot(0, 0, marker='*', color=GREY, ms=9, mec='white', mew=.8, zorder=3); ax.set_xlim(sf[0], sf[-1]); ax.set_ylim(tf[0], tf[-1]); ax.set_box_aspect(1); ax.grid(color='#e6e6e6', lw=.6); ax.set_axisbelow(True)
            xl_, yl_ = AP.labels(p); ax.set_title(wtitle(p), fontsize=9); ax.set_xlabel(AP.wrap(xl_, 58) + '\n' + AP.UNIT, fontsize=8); ax.set_ylabel(AP.wrap(yl_, 62) + '\n' + AP.UNIT, fontsize=8)
            ax.text(.03, .03, 'KL(all ‖ first n) on this slice, nats\n' + '\n'.join('%s: %.3f' % (fmt(n), row['per_n'][n]['kl_all_n']) for n in show), transform=ax.transAxes, fontsize=7.5, color=INK, va='bottom',
                    bbox=dict(fc='white', ec='#cccccc', lw=.6, alpha=.92, boxstyle='round,pad=0.3'))
    H = [plt.Line2D([], [], color=col, lw=1.6, marker='o', ms=5, mec='white', label='first ' + fmt(n)) for n, col in zip(show, RAMP[-len(show):])] + [plt.Line2D([], [], color=INK, lw=2.3, marker='+', ms=9, mew=2, label='all ' + fmt(N) + ' contexts'),
         plt.Line2D([], [], color=GREY, marker='*', ls='', ms=9, label='base point (a sample of the all-contexts posterior)')]
    fig.suptitle(a.title + '\nexact posterior on each plane as contexts are added: the level set 2 nats above the minimum (a Gaussian\'s 2 s.d. contour) and the minimum', fontsize=11, y=.995)
    H_ = 5.9 * len(bases) + 2.2; fig.text(.5, .2 / H_, AP.wrap(FOOT_STAB, 46 * len(cols)), ha='center', va='bottom', fontsize=8.5, color='#666666'); fig.legend(handles=H, loc='upper center', bbox_to_anchor=(.5, 1 - .7 / H_), ncol=min(len(H), 4), frameon=False, fontsize=9); fig.tight_layout(rect=(0, 1.0 / H_, 1, 1 - 1.3 / H_), h_pad=1.5)
    fig.savefig(a.pre + '_stab.png', dpi=140); plt.close(fig); print('WROTE', a.pre + '_stab.png')

    # ---- (B) convergence against n
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.9)); nn = np.array(bnd[:-1], float); seen = set()
    for row in summ['planes']:
        k = kind(row['plane']); col = CAT.get(k, GREY); lab = SHORT.get(k, k) if k not in seen else None; seen.add(k)
        axs[0].plot(nn, [max(row['per_n'][n]['kl_all_n'], 1e-6) for n in bnd[:-1]], color=col, lw=1.6, marker='o', ms=4.5, mec='white', mew=.7, label=lab)
        axs[1].plot(nn, [max(row['per_n'][n]['shift'], 1e-4) for n in bnd[:-1]], color=col, lw=1.6, marker='o', ms=4.5, mec='white', mew=.7, label=lab)
        bl = [x for x in row['blocks'] if x['lo'] > 0]
        axs[0].plot([262144 * 1.0] * len(bl), [max(x['kl_all_block'], 1e-6) for x in bl], ls='', marker='_', color=col, ms=9, mew=1.3, alpha=.8); axs[1].plot([262144] * len(bl), [max(x['shift'], 1e-4) for x in bl], ls='', marker='_', color=col, ms=9, mew=1.3, alpha=.8)
    g = np.geomspace(bnd[0], bnd[-2], 60); cm = float(np.median([r_['c_fit'] for r_ in summ['planes']]))
    axs[0].plot(g, cm * (1 / g - 1 / N), color=INK, lw=1., ls=(0, (4, 3)), label='c·(1/n − 1/N), median c = %.0f' % cm); axs[1].plot(g, np.sqrt(be * (1 / g - 1 / N)), color=INK, lw=1., ls=(0, (4, 3)), label='√(β(1/n − 1/N))')
    for ax, yl, tt in ((axs[0], 'KL(all contexts ‖ first n) on the slice, nats', 'How far the n-context slice is from the all-contexts slice'), (axs[1], 'displacement of the minimum, slice s.d.', 'How far the minimum on the plane has moved')):
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('contexts n (first n of the pool)'); ax.set_ylabel(yl); ax.set_title(tt); ax.grid(color='#e6e6e6', lw=.6, which='major'); ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False); ax.legend(frameon=False, fontsize=8.5, loc='lower left')
    fig.suptitle(AP.wrap(a.title + '. One line per plane (12 planes: 5 kinds of direction × 2 posterior samples, plus readout-only planes). Short dashes at 262,144: the same quantity for the other, disjoint blocks of 262,144 contexts, i.e. how much one block of that size differs from all contexts. Dashed black: the rate expected from sampling noise alone.', 175), fontsize=9.5); fig.tight_layout(rect=(0, 0, 1, .9))
    fig.savefig(a.pre + '_conv.png', dpi=140); plt.close(fig); print('WROTE', a.pre + '_conv.png')

    # ---- (C) all-contexts exact against the Ansatz
    if a.ansatz:
        A, am = load(a.ansatz); na = am['args']['n']; fig, axs = plt.subplots(len(bases), len(cols), figsize=(4.6 * len(cols), 5.9 * len(bases) + 2.2), squeeze=False); summ['ansatz'] = []; summ['ansatz_n'] = na
        for r, b in enumerate(bases):
            for c, cn in enumerate(cols):
                ax = axs[r][c]; p = P.get((b, cn)); q = A.get((b, cn))
                if p is None or q is None or 'Q' not in q: ax.axis('off'); continue
                assert np.allclose(p['s'], q['s']) and np.allclose(p['t'], q['t']) and np.allclose(np.array(p['prior']), np.array(q['prior']), atol=2e-4), (b, cn)
                sf, tf, U, _ = EN[(b, cn)]; S_, T_ = np.meshgrid(sf, tf, indexing='ij'); ref = U[N]; s, t = np.array(p['s']), np.array(p['t']); st = dict(base=b, plane=cn)
                if na in U: un = U[na]; ax.contour(S_, T_, un - un.min(), levels=LEV, colors=['#9a9a9a'], linewidths=1.1); st['kl_all_own'] = kl(ref, un)
                ax.contour(S_, T_, ref - ref.min(), levels=LEV, colors=[INK], linewidths=2.2); ax.plot(*argmin2(sf, tf, ref), marker='+', color=INK, ms=11, mew=2.2, zorder=5)
                for k, col, ls in (('sc', BLUE, '-'), ('ref_sc', ORANGE, (0, (5, 2.5)))):
                    Q = fine(s, t, q['Q'][k])[2]; ax.contour(S_, T_, Q - Q.min(), levels=LEV, colors=[col], linewidths=1.7, linestyles=[ls]); ax.plot(*argmin2(sf, tf, Q), marker='o', color=col, ms=7, mec='white', mew=1.5, zorder=6)
                    st['kl_all_' + k] = kl(ref, Q); st['kl_' + k + '_all'] = kl(Q, ref)
                    if na in U: st['kl_own_' + k] = kl(U[na], Q)
                st['edge_all'] = edge(ref); summ['ansatz'].append(st)
                ax.plot(0, 0, marker='*', color=GREY, ms=9, mec='white', mew=.8, zorder=4); ax.set_xlim(sf[0], sf[-1]); ax.set_ylim(tf[0], tf[-1]); ax.set_box_aspect(1); ax.grid(color='#e6e6e6', lw=.6); ax.set_axisbelow(True)
                xl_, yl_ = AP.labels(p); ax.set_title(wtitle(p), fontsize=9); ax.set_xlabel(AP.wrap(xl_, 58) + '\n' + AP.UNIT, fontsize=8); ax.set_ylabel(AP.wrap(yl_, 62) + '\n' + AP.UNIT, fontsize=8)
                ax.text(.03, .03, 'KL(exact, all contexts ‖ ·) on this slice, nats\nfull %.3f   closed form %.3f' % (st['kl_all_sc'], st['kl_all_ref_sc']) + ('\nexact on the first %s: %.3f' % (fmt(na), st['kl_all_own']) if 'kl_all_own' in st else ''),
                        transform=ax.transAxes, fontsize=7.8, color=INK, va='bottom', bbox=dict(fc='white', ec='#cccccc', lw=.6, alpha=.92, boxstyle='round,pad=0.3'))
        H = [plt.Line2D([], [], color=INK, lw=2.2, marker='+', ms=9, mew=2, label='exact posterior, all ' + fmt(N) + ' contexts'), plt.Line2D([], [], color='#9a9a9a', lw=1.1, label='exact posterior, first ' + fmt(na) + ' (the contexts the Ansatz readout step sees)'),
             plt.Line2D([], [], color=BLUE, lw=1.7, marker='o', ms=6, mec='white', label=a.alabel), plt.Line2D([], [], color=ORANGE, lw=1.7, ls=(0, (5, 2.5)), marker='o', ms=6, mec='white', label='best closed form (one inversion per W)')]
        fig.suptitle(a.title + '\nlevel sets 0.5, 2 and 4.5 nats above each curve\'s own minimum', fontsize=11, y=.995)
        H_ = 5.9 * len(bases) + 2.2; fig.text(.5, .2 / H_, AP.wrap(FOOT_ANS, 46 * len(cols)), ha='center', va='bottom', fontsize=8.5, color='#666666'); fig.legend(handles=H, loc='upper center', bbox_to_anchor=(.5, 1 - .7 / H_), ncol=2, frameon=False, fontsize=9); fig.tight_layout(rect=(0, 1.0 / H_, 1, 1 - 1.3 / H_), h_pad=1.5)
        fig.savefig(a.pre + '_ansatz.png', dpi=140); plt.close(fig); print('WROTE', a.pre + '_ansatz.png')
    json.dump(summ, open(a.pre + '_summary.json', 'w'), indent=1)
    for row in summ['planes']: print(row['base'], row['plane'][:14], ' '.join('%s %.3f/%.2f' % (fmt(n), row['per_n'][n]['kl_all_n'], row['per_n'][n]['shift']) for n in bnd[:-1] if n in show or n > 262144), '| c %.0f -> pop %.4f | edge %.3f' % (row['c_fit'], row['kl_population_to_all_estimate'], row['edge_all']))
    for st in summ.get('ansatz', []): print('ANSATZ', st['base'], st['plane'][:14], {k: round(v, 4) for k, v in st.items() if isinstance(v, float)})


if __name__ == '__main__':
    main()
