"""Gallery of chosen plain-MSE soft-direction planes (NOTEBOOK 15.83). Env: QC_HIDE=gauss drops the per-slice Gaussian (ellipses and number); QC_TITLE=plain keeps only the panel heading; QC_LEGEND=<panel index or -1 for none>. Usage: q_crescent_gallery.py <out png> <ncols> <fit> "<suptitle>" item ...
item = "<prefix (.pt)>|<chain>:<plane>|<panel heading>[|<x note>|<y note>]"; a note is "low end text;high end text", drawn small and grey inside the frame along that axis (what moving along the axis does, NOTEBOOK 15.87). Curves as q_crescent_plot.py: exact slice (blue, filled), Ansatz with the named fit (green), NNGP (purple, dotted),
Gaussian with the slice's own mean and covariance (grey dashed, 1/2/3 s.d.), the posterior sample (orange cross). Contours 0.5 / 2 / 4.5 nats above each curve's own minimum on the plane."""
import math, os, sys, torch
HIDE = os.environ.get('QC_HIDE', ''); PLAIN = os.environ.get('QC_TITLE', '') == 'plain'; LEG = int(os.environ.get('QC_LEGEND', '0'))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
out, nc, fit, sup = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]; items = sys.argv[5:]; th = torch.linspace(0, 2 * math.pi, 200); cache = {}
ORD = {1: 'softest', 2: 'second-softest', 3: 'third-softest', 4: 'fourth-softest'}; nr = math.ceil(len(items) / nc)
fig, axs = plt.subplots(nr, nc, figsize=(5.6 * nc, 5.7 * nr + (1.1 if sup else 0)), squeeze=False)
for ax in axs.flatten()[len(items):]: ax.axis('off')
for n_, it in enumerate(items):
    pre, sp, head, *notes = it.split('|'); ch, nm = sp.split(':'); R = cache.setdefault(pre, torch.load(pre + '.pt', weights_only=False)['planes']); p = [q for q in R if q['chain'] == int(ch) and q['name'] == nm][0]
    ax = axs.flatten()[n_]; S, T, dU = p['S'], p['T'], p['dU']
    ax.contourf(S, T, dU.T.clamp(max=12.), levels=[0, .5, 2, 4.5, 8, 12], cmap='Blues_r', alpha=.5); ax.contour(S, T, dU.T, levels=[.5, 2., 4.5], colors=['#1f4e79'], linewidths=1.8)
    ax.plot([], [], color='#1f4e79', lw=1.8, label='exact landscape (loss + prior) on this plane')
    c11, c12, c22 = p['cov']; ev_, V = torch.linalg.eigh(torch.tensor([[c11, c12], [c12, c22]], dtype=torch.float64))
    for rad in (() if 'gauss' in HIDE else (1, 2, 3)):
        el = torch.tensor(p['mean'], dtype=torch.float64)[:, None] + V @ (rad * ev_.clamp_min(0).sqrt()[:, None] * torch.stack([th.cos(), th.sin()]).double())
        ax.plot(el[0], el[1], color='0.4', lw=.9, ls='--', label='best Gaussian for this slice (its own mean, covariance), 1 / 2 / 3 s.d.' if rad == 1 else None)
    ax.contour(S, T, p['Q'][fit].T, levels=[.5, 2., 4.5], colors=['#1b7837'], linewidths=1.5); ax.plot([], [], color='#1b7837', lw=1.5, label='Ansatz (Gaussian on W × exact readout)')
    ax.plot([0], [0], marker='+', color='#c1622b', ms=12, mew=2.2, ls='none', label='the posterior sample the plane goes through'); ax.set_xlim(float(S[0]), float(S[-1])); ax.set_ylim(float(T[0]), float(T[-1])); ax.tick_params(labelsize=8); ax.grid(alpha=.15)
    xl, yl = [ORD[int(c)] + ' direction of the energy at the sample' for c in nm[4:6]]; ax.set_xlabel(xl + ' (prior s.d.)', fontsize=8.5); ax.set_ylabel(yl + ' (prior s.d.)', fontsize=8.5)
    nk = dict(fontsize=7.2, color='0.33', style='italic', transform=ax.transAxes, zorder=6)
    if len(notes) > 0 and notes[0]: lo, hi = notes[0].split(';'); ax.text(.055, .012, lo, ha='left', va='bottom', **nk); ax.text(.985, .012, hi, ha='right', va='bottom', **nk)
    if len(notes) > 1 and notes[1]: lo, hi = notes[1].split(';'); ax.text(.012, .06, lo, ha='left', va='bottom', rotation=90, **nk); ax.text(.012, .985, hi, ha='left', va='top', rotation=90, **nk)
    e = ' (min on box edge)' if p['min_on_edge'][fit] else ''
    kltxt = (f"KL(exact slice ‖ Ansatz slice) {p['kl_q'][fit]:.2f} nats{e}" if 'gauss' in HIDE else f"KL(exact slice ‖ ·), nats: best Gaussian {p['kl']:.2f}, Ansatz {p['kl_q'][fit]:.2f}{e}")
    if head or not PLAIN: ax.set_title(head if PLAIN else f"{head}\n{kltxt}\nsample is {p['U_point'] - p['U_min']:.0f} nats above this plane's minimum", fontsize=9)
    if n_ == LEG: ax.legend(fontsize=7.6 if PLAIN else 6.8, loc='best', framealpha=.92)
    print('PANEL', head, sp, 'best Gaussian %.3f' % p['kl'], 'Ansatz %.3f' % p['kl_q'][fit], 'NNGP %.3f' % p['kl_q']['nngp'], 'edge mass %.4f' % p['edge_mass'], 'open' if p['open'] else '')
fig.suptitle(sup, fontsize=11) if sup else None; fig.tight_layout(rect=(0, 0, 1, .965 if sup else 1)); fig.savefig(out, dpi=140); print('FIG', out)
