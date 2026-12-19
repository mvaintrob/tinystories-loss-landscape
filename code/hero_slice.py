"""Hero slice: exact joint (W, A) true-CE posterior, the Ansatz and ONE JOINT GAUSSIAN on a readout plane through a posterior sample.

Same fitted q(W) for both approximations (cecond_ladder.py rungs):
  sc  : the Ansatz of the tables, q(W) x N(b; m(W), H(W)^-1), self-consistent readout Gaussian recomputed at every W.
  lin : m linear in W - mu, precision frozen at mu: a joint Gaussian in (W, b). This is the "single Gaussian" scored in NOTEBOOK 15.21 / 15.27
        (97-110 nats summed over both KLs against 7-9 for sc). It is not an optimized Gaussian.
At a posterior sample (W_i, b_i) both conditionals of b given W_i are Gaussians: N(m_sc, P_sc^-1) and N(m_lin, P_mu^-1). The exact conditional is
exp(-U(W_i, b)). Planes (W fixed at W_i, all other readout coordinates fixed at the sample's):
  gauss_error : axis s = the direction m_lin(W_i) - m_sc(W_i), i.e. the direction in which the single Gaussian's prediction of the readout given
                THIS sample's W is furthest from the Ansatz's (chosen per sample, using W_i: not a fixed direction of weight space);
                axis t = a random readout direction. Both orthonormal in the metric of the sc conditional, so the Ansatz's slice is a unit circle
                centred at the origin of the plotted coordinates; the sample sits at (xi_s, xi_t).
  control     : two random readout directions (no selection).
Stored per sample: delta = |L_sc^T (m_lin - m_sc)| (distance between the two conditional means in sc s.d.; delta^2 / 2 nats), the sample's
standardized residuals, and log N_sc(b_i | W_i) - log N_lin(b_i | W_i).
Output JSON: panels with grids of exact energy E and -log density of sc / lin (each minus its own grid minimum), slice KLs on the grid.
Usage: hero_slice.py --out <json> --q <W gauss .pt> --ce <dir with ref/samples.pt> --n --beta --gamma [--bases s0,...,s7] [--control s0,s4]
       (env as for cecond.py: TS_LOSS=lnq TS_GAMMA TS_BETA TS_PREP TS_ROOT TS_CODE)
"""
import argparse, json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cecond as CC
from cecond_ladder import Ladder
DEV = 'cuda'


def slice_kl(E, Q):
    """KL(exact slice || q slice) and the reverse, both normalised on the grid; mass of the exact slice on the grid edge."""
    p = torch.softmax(-E.reshape(-1), 0); q = torch.softmax(-Q.reshape(-1), 0); edge = torch.zeros_like(E, dtype=torch.bool); edge[0] = edge[-1] = True; edge[:, 0] = edge[:, -1] = True
    return dict(kl_exact_q=float((p * (p.clamp_min(1e-300).log() - q.clamp_min(1e-300).log())).sum()), kl_q_exact=float((q * (q.clamp_min(1e-300).log() - p.clamp_min(1e-300).log())).sum()), exact_edge_mass=float(p[edge.reshape(-1)].sum()))


@torch.no_grad()
def main(a):
    C = CC.CE(a); pr = C.pr; m, D, D0, d = pr.m, pr.D, pr.D0, pr.d; Nw, Nb = m * D0, m * d; t0 = time.time(); T = lambda: f'[{time.time() - t0:5.0f}s]'
    g = torch.load(a.q, map_location=DEV, weights_only=False); mu = g['mu'].double().reshape(-1); del g
    LD = Ladder(C, mu, a); print(T(), 'centre', json.dumps(LD.centre), flush=True)
    rs = torch.load(f'{a.ce}/ref/samples.pt'); out = dict(args=vars(a), dims=dict(m=m, D0=D0, d=d, Nw=Nw, Nb=Nb), samples={}, panels=[]); save = lambda: json.dump(out, open(a.out, 'w'))
    ctrl = set(x for x in a.control.split(',') if x); gen = torch.Generator(device=DEV); gen.manual_seed(a.seed)
    for bn in [x for x in a.bases.split(',') if x]:
        c_ = int(bn[1:]); x = rs[c_, -1].double().to(DEV); W = x[:, :D0].contiguous(); b = x[:, D0:].contiguous(); r, phi, dg = LD.rungs(W)
        msc, Lsc = r['sc']; mlin, Llin = r['lin']; hsc = float(Lsc.diagonal().log().sum()); hlin = float(Llin.diagonal().log().sum())
        wh = lambda v: Lsc.T @ v.reshape(-1); dv = mlin - msc; delta = float(wh(dv).norm()); e1 = dv / delta

        def rand_dir(*orth):
            v = torch.linalg.solve_triangular(Lsc.T, torch.randn(Nb, 1, device=DEV, dtype=torch.float64, generator=gen), upper=True)[:, 0].view(m, d)   # a draw of the sc conditional's noise
            for o in orth: v = v - float(wh(v) @ wh(o)) * o
            return v / float(wh(v).norm())
        e2 = rand_dir(e1); e3 = rand_dir(e1, e2); rsd = wh(b - msc); xi = [float(rsd @ wh(e)) for e in (e1, e2, e3)]
        qsc = lambda bb: .5 * float(wh(bb - msc).square().sum()); qlin = lambda bb: .5 * float((Llin.T @ (bb - mlin).reshape(-1)).square().sum())
        info = dict(chain=c_, newton=dg['newton'], vg_iters=dg['vg_iters'], delta_sc_sd=delta, half_delta2_nats=.5 * delta ** 2, sample_resid=dict(gauss_error_dir=xi[0], random1=xi[1], random2=xi[2]),
                    xi2_over_Nb_sc=2 * qsc(b) / Nb, xi2_over_Nb_lin=2 * qlin(b) / Nb, logN_sc_minus_logN_lin_at_sample=(hsc - qsc(b)) - (hlin - qlin(b)), half_logdet_sc=hsc, half_logdet_lin=hlin,
                    rms_mean_diff_prior_units=float(dv.square().mean().sqrt()), rms_m_sc_prior_units=float(msc.square().mean().sqrt()))
        out['samples'][bn] = info; print(T(), 'SAMPLE', bn, json.dumps(info), flush=True)
        planes = [('gauss_error', e1, e2, xi[0], xi[1], -a.lim, max(delta, 0.) + a.lim)] + ([('control', e2, e3, xi[1], xi[2], -a.lim, a.lim)] if bn in ctrl else [])
        for kind, ea, eb, xa, xb, lo, hi in planes:
            ns = int(round((hi - lo) / a.step)) + 1; sg = torch.linspace(lo, hi, ns, dtype=torch.float64); tg = torch.linspace(-a.lim, a.lim, int(round(2 * a.lim / a.step)) + 1, dtype=torch.float64)
            E = torch.zeros(len(sg), len(tg), dtype=torch.float64); Qs = torch.zeros_like(E); Ql = torch.zeros_like(E)
            for i, s in enumerate(sg.tolist()):
                for j, t in enumerate(tg.tolist()):
                    bb = b + (s - xa) * ea + (t - xb) * eb; E[i, j] = C.U(W, phi, bb)[0]; Qs[i, j] = qsc(bb); Ql[i, j] = qlin(bb)
            p = dict(kind=kind, base=bn, s=sg.tolist(), t=tg.tolist(), sample_at=[xa, xb], E0=float(E.min()), Qsc0=float(Qs.min()), Qlin0=float(Ql.min()),
                     E=[[round(v, 4) for v in row] for row in (E - E.min()).tolist()], Qsc=[[round(v, 4) for v in row] for row in (Qs - Qs.min()).tolist()], Qlin=[[round(v, 4) for v in row] for row in (Ql - Ql.min()).tolist()],
                     kl_sc=slice_kl(E, Qs), kl_lin=slice_kl(E, Ql), delta_sc_sd=delta,
                     xlabel=('readout direction in which the single Gaussian\'s prediction for this sample\'s W is furthest from the Ansatz\'s' if kind == 'gauss_error' else 'a random readout direction'),
                     ylabel='a random readout direction' if kind == 'gauss_error' else 'a second random readout direction')
            out['panels'].append(p); save(); print(T(), 'PANEL', bn, kind, 'grid', len(sg), 'x', len(tg), 'slice KL(exact||.) sc %.4f lin %.4f  edge mass %.3f' % (p['kl_sc']['kl_exact_q'], p['kl_lin']['kl_exact_q'], p['kl_sc']['exact_edge_mass']), flush=True)
        del r, phi, Lsc
    ds = torch.tensor([v['delta_sc_sd'] for v in out['samples'].values()]); dl = torch.tensor([v['logN_sc_minus_logN_lin_at_sample'] for v in out['samples'].values()])
    out['summary'] = dict(n_samples=len(ds), delta_mean=float(ds.mean()), delta_sd=float(ds.std()) if len(ds) > 1 else None, logN_diff_mean=float(dl.mean()), logN_diff_se=float(dl.std() / len(dl) ** .5) if len(dl) > 1 else None)
    out['seconds'] = time.time() - t0; save(); print('SUMMARY', json.dumps(out['summary'])); print('HERO_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--q', required=True); ap.add_argument('--ce', required=True); ap.add_argument('--n', type=int, default=16384); ap.add_argument('--beta', type=float, default=3000.); ap.add_argument('--gamma', type=float, default=1e4)
    ap.add_argument('--bases', default='s0,s1,s2,s3,s4,s5,s6,s7'); ap.add_argument('--control', default='s0,s4'); ap.add_argument('--lim', type=float, default=3.5); ap.add_argument('--step', type=float, default=.25)
    ap.add_argument('--chunk', type=int, default=512); ap.add_argument('--seed', type=int, default=71)
    ap.add_argument('--vg', type=int, default=8); ap.add_argument('--nxi', type=int, default=16); ap.add_argument('--vgtol', type=float, default=.05); ap.add_argument('--vgeta', type=float, default=.5); ap.add_argument('--fd', type=float, default=1e-2)
    main(ap.parse_args())
