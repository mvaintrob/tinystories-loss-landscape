"""Plots for ansatz_slices.py (numpy + matplotlib only).
Planes: level sets at 0.5 / 2 / 4.5 nats above each curve's own minimum on the plane (where a Gaussian has its 1, 2, 3 s.d. contours):
exact posterior (dark, solid), full Ansatz 'sc' (blue, solid), best closed form 'ref_sc' (orange, dashed). Per panel: KL between the slice
densities on the grid, exact || Ansatz, and the mass each puts on the grid edge (large edge mass = the grid cuts the density; KL then a lower bound).
Usage: ansatz_slices_plot.py <json> <out prefix> [title]
"""
import json, os, re, sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
INK, BLUE, ORANGE, GREY = '#191919', '#257de0', '#f47230', '#666666'
CUB = dict(W_W_to_readout='plane: a W direction × a readout direction (largest cubic coupling)', readout_readout_to_W='plane: a readout direction × a W direction', readout_only='plane: two readout directions', joint='joint direction', W_marginal='W only')
LEV = [.5, 2., 4.5]; NAME = dict(sc='full Ansatz: Gaussian on incoming weights × readout Gaussian from a few Newton steps + self-consistent averaging', ref_sc='best closed form: same Gaussian on incoming weights × readout Gaussian from one matrix inversion per W'); SHORTN = ['full', 'closed form']
if os.environ.get('SL_NAMES'): NAME['sc'], NAME['ref_sc'] = os.environ['SL_NAMES'].split('|'); SHORTN = os.environ['SL_SHORT'].split('|')      # other pairs of approximations (quadratic twin)
KINDS = [k for k in os.environ.get('SL_KINDS', '').split(',') if k]; EXACT = os.environ.get('SL_EXACT', 'exact posterior')
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#999999', 'axes.linewidth': .8, 'axes.titlesize': 9.5, 'axes.labelcolor': INK, 'xtick.color': GREY, 'ytick.color': GREY})

# ---- plain-language context: how each direction was chosen (figures are read without the code)
SH = dict(shift='trained weights → posterior centre', stiff='most data-constrained', rel='random, data-constrained', rand='random', neuron='single neuron')
DESC = dict(
    shift='Incoming-weight direction: from the trained weights to the centre of the fitted posterior Gaussian, i.e. the way the data moved the incoming weights as a whole',
    stiff='Incoming-weight direction: the one combination of incoming weights, across all neurons, that the data pins down most relative to the prior ({x})',
    rel='Incoming-weight direction: a random mixture of the directions the data constrains, each weighted by how much narrower than the prior it is. Generic, but not prior-dominated',
    rand='Incoming-weight direction: random, drawn with the posterior\'s own covariance. Generic; almost all of it lies where the posterior is just the prior',
    neuron='Incoming-weight direction: the incoming weights of the single neuron that moved most ({x}), along its own displacement')
RESP = 'Readout direction: the one in which the best readout weights move when the incoming weights move along the horizontal axis (found by re-solving the readout one step either side). The readout direction most coupled to it'
UNIT = '(unit: 1 s.d. of the Ansatz on this slice)'
FOOT = ('How to read. Each panel is a 2-D plane through one sample of the exact posterior (grey star); the other 33,022 coordinates are held at that sample, so a panel shows a slice of the density, not a marginal. '
        'Curves are level sets 0.5, 2 and 4.5 nats above each density\'s own minimum on the plane, where a Gaussian has its 1, 2 and 3 s.d. contours. An approximation that is exact on the plane has its curves on top of the black ones; '
        'a displaced centre or a different width shows directly. The number in each panel is the KL divergence between the two densities restricted to the plane (0 = identical); it is not a share of the total KL.')


def wname(p, k=None):
    k = k or p.get('wdir', ''); return re.sub(r'\d+$', '', k)


def xdesc(p, k=None, lab=None):
    k = wname(p, k); lab = lab or p.get('xlabel', ''); m = re.search(r'\(variance ([0-9.]+) of the prior\)', lab); n_ = re.search(r'neuron (\d+)', lab)
    return DESC[k].format(x=('its posterior variance is %s of the prior\'s' % m.group(1)) if m else ('neuron %s' % n_.group(1) if n_ else '')) if k in DESC else lab


def labels(p):
    """Horizontal and vertical axis text for a panel, in words."""
    if p['kind'] == 'W_readout': return xdesc(p), RESP
    if p['kind'] == 'readout_readout':
        a_, b_ = (re.findall(r'"(\w+)"', p['xlabel']) + ['?'])[0], (re.findall(r'"(\w+)"', p['ylabel']) + ['?'])[0]
        return ('Readout direction: the one most coupled to the "%s" incoming-weight direction (the vertical axis of that panel)' % SH.get(wname(p, a_), a_),
                'Readout direction: the one most coupled to the "%s" incoming-weight direction, made orthogonal to the horizontal one. Incoming weights do not move in this panel' % SH.get(wname(p, b_), b_))
    if p['kind'] in ('W_W', 'W_W_marg'):
        a_, b_ = p['pair'].split(':'); return xdesc(p, a_, p['xlabel']), xdesc(p, b_, p['ylabel']) + '. Made orthogonal to the horizontal one'
    return p.get('xlabel', ''), p.get('ylabel', '')


def spline(x, Y, xf):
    """Natural cubic spline along axis 0 of Y (len(x), k) evaluated at xf."""
    x = np.asarray(x); n = len(x); h = np.diff(x); A = np.zeros((n, n)); R = np.zeros((n, Y.shape[1])); A[0, 0] = A[-1, -1] = 1.
    for i in range(1, n - 1):
        A[i, i - 1], A[i, i], A[i, i + 1] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]; R[i] = 3 * ((Y[i + 1] - Y[i]) / h[i] - (Y[i] - Y[i - 1]) / h[i - 1])
    c = np.linalg.solve(A, R); j = np.clip(np.searchsorted(x, xf) - 1, 0, n - 2); dx = (xf - x[j])[:, None]; hj = h[j][:, None]
    b = (Y[j + 1] - Y[j]) / hj - hj * (2 * c[j] + c[j + 1]) / 3; d = (c[j + 1] - c[j]) / (3 * hj); return Y[j] + b * dx + c[j] * dx ** 2 + d * dx ** 3


def fine(s, t, Z, n=121):
    sf = np.linspace(s[0], s[-1], n); tf = np.linspace(t[0], t[-1], n); return sf, tf, spline(t, spline(s, np.asarray(Z), sf).T, tf).T


def stats(P, Q):
    p = np.exp(-(P - P.min())); p /= p.sum(); q = np.exp(-(Q - Q.min())); q /= q.sum(); edge = lambda w: float(w[0].sum() + w[-1].sum() + w[1:-1, 0].sum() + w[1:-1, -1].sum())
    return float((p * (np.log(p + 1e-300) - np.log(q + 1e-300))).sum()), float((q * (np.log(q + 1e-300) - np.log(p + 1e-300))).sum()), edge(p), edge(q)


def panel(ax, p, legend=False):
    s, t = np.array(p['s']), np.array(p['t']); sf, tf, E = fine(s, t, p['E']); S_, T_ = np.meshgrid(sf, tf, indexing='ij'); E = E - E.min(); out = {}
    ax.contour(S_, T_, E, levels=LEV, colors=[INK], linewidths=2.2); i, j = np.unravel_index(E.argmin(), E.shape); ax.plot(sf[i], tf[j], marker='+', color=INK, ms=11, mew=2.2, zorder=5)
    for k, col, ls in (('sc', BLUE, '-'), ('ref_sc', ORANGE, (0, (5, 2.5)))):
        _, _, Q = fine(s, t, p['Q'][k]); Q = Q - Q.min(); ax.contour(S_, T_, Q, levels=LEV, colors=[col], linewidths=1.7, linestyles=[ls]); i, j = np.unravel_index(Q.argmin(), Q.shape)
        ax.plot(sf[i], tf[j], marker='o', color=col, ms=7, mec='white', mew=1.5, zorder=6); out[k] = stats(E, Q)
    ax.plot(0, 0, marker='*', color=GREY, ms=9, mec='white', mew=.8, zorder=4); ax.set_xlim(s[0], s[-1]); ax.set_ylim(t[0], t[-1]); ax.set_box_aspect(1); ax.grid(color='#e6e6e6', lw=.6); ax.set_axisbelow(True)
    ax.text(.03, .03, 'KL(exact ‖ ·) on this slice\n%s %.2f   %s %.2f nats' % (SHORTN[0], out['sc'][0], SHORTN[1], out['ref_sc'][0]) + ('\n(exact: %.0f%% of mass on the grid edge)' % (100 * out['sc'][2]) if out['sc'][2] > .02 else ''),
            transform=ax.transAxes, fontsize=8, color=INK, va='bottom', bbox=dict(fc='white', ec='#cccccc', lw=.6, alpha=.92, boxstyle='round,pad=0.3'))
    return out


def handles():
    return [plt.Line2D([], [], color=INK, lw=2.2, marker='+', ms=9, mew=2, label=EXACT + ' (+ its minimum on the plane)'), plt.Line2D([], [], color=BLUE, lw=1.7, marker='o', ms=6, mec='white', label=NAME['sc']),
            plt.Line2D([], [], color=ORANGE, lw=1.7, ls=(0, (5, 2.5)), marker='o', ms=6, mec='white', label=NAME['ref_sc']), plt.Line2D([], [], color=GREY, marker='*', ls='', ms=9, label='base point of the plane')]


def wrap(s, n=46):
    w, line, out = s.split(), '', []
    for x in w:
        if len(line) + len(x) + 1 > n: out.append(line); line = x
        else: line = (line + ' ' + x).strip()
    return '\n'.join(out + [line])


def main():
    d = json.load(open(sys.argv[1])); pre = sys.argv[2]; title = sys.argv[3] if len(sys.argv) > 3 else ''; P = d['panels']; summ = []
    bases = list(dict.fromkeys(p['base'] for p in P if p['kind'] != 'cubic'))
    for kind, fn in (('main', [p for p in P if p['kind'] != 'cubic' and (not KINDS or p['kind'] in KINDS)]), ('cubic', [p for p in P if p['kind'] == 'cubic' and not p.get('name', '').startswith(('readout_only', 'joint', 'W_marginal'))])):
        if not fn: continue
        rows = bases if kind == 'main' else ['x0']; ncol = max(sum(1 for p in fn if p['base'] == b) for b in rows); fig, axs = plt.subplots(len(rows), ncol, figsize=(4.8 * ncol, 5.9 * len(rows) + 2.0), squeeze=False)
        for r, b in enumerate(rows):
            pp = [p for p in fn if p['base'] == b]
            for c in range(ncol):
                ax = axs[r][c]
                if c >= len(pp): ax.axis('off'); continue
                p = pp[c]; st = panel(ax, p, legend=(r == 0 and c == 0)); xl_, yl_ = labels(p); ax.set_xlabel(wrap(xl_, 58) + '\n' + UNIT, fontsize=8); ax.set_ylabel(wrap(yl_, 62) + '\n' + UNIT, fontsize=8)
                ttl = p['base_label'] if kind == 'main' else CUB.get(p.get('name', '').rsplit('_', 1)[0], p.get('name', ''))
                if kind == 'cubic':
                    ax.set_xlabel(p['xlabel'] + '\n(s.d. of the single Gaussian of the earlier figures)', fontsize=8.5); ax.set_ylabel(p['ylabel'] + '\n(same units)', fontsize=8.5)
                    sf, tf, E = fine(np.array(p['s']), np.array(p['t']), p['E']); S2, T2 = np.meshgrid(sf, tf, indexing='ij'); kg = stats(E - E.min(), .5 * (S2 ** 2 + T2 ** 2))[0]
                    for r_ in (1, 2, 3): th = np.linspace(0, 2 * np.pi, 200); ax.plot(r_ * np.cos(th), r_ * np.sin(th), color='#aaaaaa', lw=.9, ls=':', zorder=1)
                    ax.text(.97, .97, 'dotted: the single Gaussian\nKL(exact ‖ it) %.2f nats' % kg, transform=ax.transAxes, fontsize=8, color=GREY, ha='right', va='top', bbox=dict(fc='white', ec='none', alpha=.85, pad=1.5)); st['gauss'] = kg
                if p['kind'] == 'W_readout': ttl = '%s\nincoming weights: %s\n× the readout direction coupled to them\n(best readout moves %.2f of its s.d. per s.d. of W)' % (p['base_label'].replace('posterior sample', 'through a posterior sample'), SH.get(wname(p), wname(p)), p['response_size'])
                elif p['kind'] == 'readout_readout': ttl = p['base_label'].replace('posterior sample', 'through a posterior sample') + '\ntwo readout directions, incoming weights fixed at the sample'
                elif p['kind'] == 'W_W': ttl = p['base_label'].replace('posterior sample', 'through a posterior sample') + '\ntwo incoming-weight directions, readout fixed at the sample\n(slice of the joint posterior)'
                elif p['kind'] == 'W_W_marg': ttl = p['base_label'].replace('posterior sample', 'through a posterior sample') + '\ntwo incoming-weight directions, readout integrated out exactly\n(slice of the posterior over incoming weights alone)'
                ax.set_title('\n'.join(wrap(l_, 50) for l_ in ttl.split('\n')), fontsize=9); summ.append(dict(base=p['base'], kind=p['kind'], name=p.get('wdir', p.get('name', p.get('pair', 'rr'))), KL_exact_full=st['sc'][0], KL_exact_closed=st['ref_sc'][0], KL_full_exact=st['sc'][1], KL_closed_exact=st['ref_sc'][1], edge_exact=st['sc'][2], edge_full=st['sc'][3], edge_closed=st['ref_sc'][3], KL_exact_single_gaussian=st.get('gauss')))
        H_ = 5.9 * len(rows) + 2.0; fig.text(.5, .25 / H_, wrap(os.environ.get('SL_FOOT', FOOT), int(46 * max(ncol, 2))), ha='center', va='bottom', fontsize=8.5, color=GREY) if kind == 'main' else None; fig.suptitle((title or 'Exact posterior against the Ansatz') + ('' if kind == 'main' else ' — planes of the earlier level-set figures') + '\nlevel sets 0.5, 2 and 4.5 nats above each curve\'s own minimum', fontsize=11, color=INK, y=1 - .12 / H_, va='top')
        fig.legend(handles=handles(), loc='upper center', bbox_to_anchor=(.5, 1 - .62 / H_), ncol=2, fontsize=8.5, frameon=False); fig.tight_layout(rect=(0, (1.05 if ncol >= 3 else 1.5) / H_, 1, 1 - 1.15 / H_), h_pad=1.5); fig.savefig(f'{pre}_{kind}.png', dpi=150); plt.close(fig); print('WROTE', f'{pre}_{kind}.png')
    if d.get('resid'):
        R = d['resid']; labs = R['labels']; groups = list(dict.fromkeys(l.split(' "')[0] if l.startswith('response') else l for l in labs)); gi = [groups.index(l.split(' "')[0] if l.startswith('response') else l) for l in labs]
        N = len(R['ce']); fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.4)); Nb = d['dims']['Nb']; ax = axs[0]
        for k, col in (('sc', BLUE), ('ref_sc', ORANGE)): ax.hist(R['xi2_over_Nb'][k], bins=14, color=col, alpha=.75, edgecolor='white', linewidth=1.2, label='%s: mean %.4f' % (NAME[k].split(' (')[0].split(':')[0], np.mean(R['xi2_over_Nb'][k])))
        ax.axvline(1., color=INK, lw=1.2); ax.axvspan(1 - (2 / Nb) ** .5, 1 + (2 / Nb) ** .5, color='#cccccc', alpha=.5, lw=0, label='expected if the conditional is exact: 1 ± %.3f' % (2 / Nb) ** .5)
        ax.set_xlabel('|standardized readout residual|² ÷ number of readout coordinates'); ax.set_ylabel('posterior samples (of %d)' % N); ax.legend(fontsize=7.5, frameon=False); ax.set_title('Size of the readout residual of posterior samples')
        ax = axs[1]; x = np.arange(len(labs))
        for k, col, off in (('sc', BLUE, -.17), ('ref_sc', ORANGE, .17)):
            z = np.array(R['z'][k]); ax.errorbar(x + off, z.mean(0), yerr=z.std(0, ddof=1) / N ** .5, fmt='o', color=col, ms=4.5, lw=1.2, label=NAME[k].split(' (')[0].split(':')[0])
        ax.axhline(0, color=INK, lw=1); ax.set_xticks([np.mean([i for i in range(len(labs)) if gi[i] == g]) for g in range(len(groups))]); ax.set_xticklabels([wrap(g, 18) for g in groups], fontsize=7.5)
        for g in range(1, len(groups)): ax.axvline(min(i for i in range(len(labs)) if gi[i] == g) - .5, color='#dddddd', lw=.8)
        ax.set_ylabel('mean standardized residual along the direction (0 if exact)'); ax.legend(fontsize=7.5, frameon=False); ax.set_title('Bias of the conditional mean, per readout direction'); ax.grid(axis='y', color='#e6e6e6', lw=.6)
        ax = axs[2]; g_ = np.linspace(-4, 4, 200); ax.plot(g_, np.exp(-g_ ** 2 / 2) / (2 * np.pi) ** .5, color=INK, lw=1.3, label='standard normal')
        for k, col in (('sc', BLUE), ('ref_sc', ORANGE)):
            z = np.array(R['z'][k]).ravel(); ax.hist(z, bins=np.linspace(-4, 4, 33), density=True, histtype='step', color=col, lw=1.8, label='%s: mean %+.2f, s.d. %.2f' % (NAME[k].split(' (')[0].split(':')[0], z.mean(), z.std()))
        ax.set_xlabel('standardized residual, all %d directions pooled' % len(labs)); ax.set_ylabel('density'); ax.legend(fontsize=7.5, frameon=False); ax.set_title('Shape of the residuals')
        for ax in axs: ax.spines[['top', 'right']].set_visible(False)
        if title: fig.suptitle(title + ' — readout of %d posterior samples against each conditional' % N, fontsize=11, color=INK)
        fig.tight_layout(rect=(0, 0, 1, .95 if title else 1)); fig.savefig(f'{pre}_resid.png', dpi=150); plt.close(fig); print('WROTE', f'{pre}_resid.png')
        se = lambda v: float(np.std(v, ddof=1) / len(v) ** .5)
        summ.append(dict(resid=dict(N=N, xi2={k: [float(np.mean(R['xi2_over_Nb'][k])), se(R['xi2_over_Nb'][k])] for k in R['V']}, V={k: [float(np.mean(R['V'][k])), se(R['V'][k])] for k in R['V']},
                                    dV_closed_minus_full=[float(np.mean(np.array(R['V']['ref_sc']) - np.array(R['V']['sc']))), se(np.array(R['V']['ref_sc']) - np.array(R['V']['sc']))],
                                    z_rms_mean={k: float(np.sqrt((np.array(R['z'][k]).mean(0) ** 2).mean())) for k in R['V']}, z_sd={k: float(np.array(R['z'][k]).std()) for k in R['V']})))
    json.dump(summ, open(f'{pre}_summary.json', 'w'), indent=1)
    for r in summ: print(json.dumps(r))


if __name__ == '__main__':
    main()
