"""Headline chart, reduced-free-energy version, from results/true_loss/cells.json: per joint (W, A) true-CE cell (LayerNorm-free last block), the share of
the reduced free energy Fbar = F - beta * L(trained weights) that an Ansatz q leaves unexplained, KL(q || posterior) / Fbar (exact identity:
Fbar_q - Fbar = KL(q || p)). Two Ansaetze: full (fitted Gaussian on W x fitted readout Gaussian) and NNGP (prior on W x fitted readout Gaussian).
Only cells with >= 16,384 contexts and the wide cell: on smaller samples Fbar referenced to the trained weights is unreliable (negative at large beta).
No new measurement. Usage: headline_chart_fbar.py <out.png>"""
import json, os, sys, textwrap
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
INK, BLUE, ORANGE, GREY = '#191919', '#257de0', '#f47230', '#666666'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); C = {c['id']: c for c in json.load(open(ROOT + '/results/true_loss/cells.json'))}
GROUPS = [('main neighborhood (s.d. 0.010 per weight)', ['n65498.b3000.g1e4', 'n65498.b10000.g1e4', 'n65498.b30000.g1e4', 'n16384.b3000.g1e4']),
          ('three times wider (s.d. 0.032)', ['n1024.b300.g1e3'])]
rows = []
for g, ids in GROUPS:
    rows.append((g, None))
    for i in ids: rows.append((None, C['noln.L7.WA.ce-sc.' + i]))
fig, ax = plt.subplots(figsize=(12.5, .55 * len(rows) + 2.9)); y = len(rows); summ = []
for g, c in rows:
    y -= 1
    if c is None: ax.text(.0085, y - .05, g, fontsize=10, fontweight='bold', color=INK, va='center', ha='right'); continue
    fb = c['F'] - c['beta'] * c['L_ck']; a = c['kl_qp']; nn = c.get('null_rev'); ax.plot([.01, 100], [y, y], color='#e6e6e6', lw=1, zorder=1)
    ax.plot(100 * a / fb, y, marker='o', color=BLUE, mec='white', mew=1, ms=10, ls='', zorder=5); ax.text(100 * a / fb * 1.25, y + .02, '%.1f%%' % (100 * a / fb), fontsize=9, color=INK, va='center', ha='left')
    if nn is not None: ax.plot(100 * nn / fb, y, marker='D', color=ORANGE, mec='white', mew=1, ms=8.5, ls='', zorder=4); ax.text(100 * nn / fb * 1.25, y + .02, '%.0f%%' % (100 * nn / fb), fontsize=9, color=INK, va='center', ha='left')
    ax.text(.0085, y, 'β = %s, %s contexts' % ('{:,.0f}'.format(c['beta']), '{:,}'.format(c['n'])), fontsize=9.5, color=INK, va='center', ha='right')
    ax.text(130, y, 'F̄ = %s nats' % '{:,.0f}'.format(fb), fontsize=9, color=GREY, va='center', ha='left')
    summ.append(dict(id=c['id'], Fbar=fb, full_kl_qp=a, nngp_kl_qp=nn, share_unexplained_full=a / fb, share_unexplained_nngp=None if nn is None else nn / fb))
ax.set_xscale('log'); ax.set_xlim(.01, 100); ax.set_ylim(-.8, len(rows) - .5); ax.set_yticks([]); ax.grid(axis='x', color='#e6e6e6', lw=.6); ax.set_axisbelow(True); ax.spines[['top', 'right', 'left']].set_visible(False)
ax.set_xticks([.01, .1, 1, 10, 100]); ax.set_xticklabels(['0.01%', '0.1%', '1%', '10%', '100%'])
ax.set_xlabel('share of the reduced free energy F̄ left unexplained = KL(Ansatz ‖ landscape) ÷ F̄   (log scale; further left is better)', fontsize=9.5)
H = [plt.Line2D([], [], color=BLUE, marker='o', ls='', ms=10, label='the Ansatz: fitted Gaussian on the incoming weights W × fitted Gaussian on the readout A given W'),
     plt.Line2D([], [], color=ORANGE, marker='D', ls='', ms=8.5, label='Gaussian-process-like Ansatz: the basin\'s own Gaussian on W × fitted Gaussian on A given W')]
fig.legend(handles=H, loc='upper left', bbox_to_anchor=(.02, 1 - .78 / fig.get_figheight()), frameon=False, fontsize=9, ncol=1)
fig.suptitle('How much of the landscape\'s reduced free energy each closed-form distribution leaves unexplained\nlast MLP block of TinyStories-1M without LayerNorm, true cross-entropy, all 33,024 weights of the block', fontsize=11.5, x=.02, ha='left', y=.995)
foot = ('How to read. One row per experiment (neighborhood size, inverse temperature β, number of contexts the loss is averaged over). F̄ = F − β × (loss of the trained weights), in nats, total over the block. '
        'The unexplained part is exact: the Ansatz\'s own reduced free energy minus the true one equals KL(Ansatz ‖ landscape). Each row is one fit and one set of Monte Carlo chains. '
        'No orange mark: the Gaussian-process-like Ansatz was not scored in that cell. Cells with fewer than 16,384 contexts in the main neighborhood are left out: there F̄ referenced to the trained weights is not a reliable denominator.')
fig.text(.02, .012, '\n'.join(textwrap.wrap(foot, 175)), fontsize=8.2, color=GREY, va='bottom', ha='left')
fig.subplots_adjust(left=.31, right=.87, top=1 - 1.6 / fig.get_figheight(), bottom=1.35 / fig.get_figheight())
fig.savefig(sys.argv[1], dpi=150); json.dump(summ, open(sys.argv[1].replace('.png', '.json'), 'w'), indent=1); print('WROTE', sys.argv[1])
for s in summ: print(s)
