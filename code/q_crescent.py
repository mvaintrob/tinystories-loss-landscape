"""Plain-MSE "crescent" planes: exact joint energy, the Ansatz and NNGP on planes through a posterior sample along its softest Hessian directions. NOTEBOOK 15.83.

Plain MSE (TS_RECENTER = mse fields): L_n = v_n^T Hb v_n / 2 with ONE output curvature Hb for every context, v_n = (phi_n - phi0_n) a + sigma phi_n b. So
    U(W, b) = |W|^2/2 + |b|^2/2 + t sum_n v_n^T Hb v_n / 2 = S(W) - hl(W) + |L(W)^T (b - m(W))|^2 / 2,     P(W) = I + Kt(W) (x) Hb,  Kt = t sigma^2 phi^T phi,
and with Kt = Q diag(kap) Q^T, Hb = V diag(h) V^T everything is diagonal in (Q, V): one 256 x 256 eigendecomposition per W.
  exact       U = S - hl + quad                    Ansatz  -log q = nlq(W) - hl + quad  (fitted Gaussian on W)          NNGP  -log q = |W|^2/2 - hl + quad
Planes through a base point x0 (posterior sample): (l1, l2) = two lowest Ritz vectors of the Hessian of U at x0 (Lanczos, autograd Hessian-vector products);
(l1, random); control (random W, random A). Box adapted as levelsets/lsg.py: region within 6.5 nats of the plane minimum. Axes: prior s.d. from x0.
Usage: q_crescent.py --out <prefix> --src <cell dir with ref/samples.pt> --n --beta --gamma --q name=<W gauss .pt> ... [--bases 0,5 --G 61 --lanczos 160]
       (env as q_slices.py: TS_LOSS=lnq TS_RECENTER=<mse fields> ...)
"""
import argparse, json, math, os, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regcond as RC
DEV = 'cuda'


def lanczos(mv, v0, k):
    """Symmetric Lanczos with full re-orthogonalisation (as levelsets/lsg.py). Ritz values ascending, Ritz vectors as rows."""
    Q = []; al = []; be = []; v = v0 / v0.norm()
    for j in range(k):
        w = mv(v); a_ = (w * v).sum(); Q.append(v); al.append(a_); Qm = torch.stack(Q); w = w - Qm.T @ (Qm @ w); w = w - Qm.T @ (Qm @ w); b_ = w.norm()
        if float(b_) < 1e-9 or j == k - 1: break
        be.append(b_); v = w / b_
    kk = len(al); Tm = torch.diag(torch.stack(al))
    for i in range(kk - 1): Tm[i, i + 1] = Tm[i + 1, i] = be[i]
    th, S = torch.linalg.eigh(Tm); return th, S.T @ torch.stack(Q)


def slice_stats(S, T, dU):
    A1, A2 = torch.meshgrid(S, T, indexing='ij'); w = torch.exp(-dU); w = w / w.sum(); mu1, mu2 = (w * A1).sum(), (w * A2).sum()
    c11 = (w * (A1 - mu1) ** 2).sum(); c22 = (w * (A2 - mu2) ** 2).sum(); c12 = (w * (A1 - mu1) * (A2 - mu2)).sum(); det = c11 * c22 - c12 ** 2
    lg = -.5 * (c22 * (A1 - mu1) ** 2 - 2 * c12 * (A1 - mu1) * (A2 - mu2) + c11 * (A2 - mu2) ** 2) / det; lg = lg - torch.logsumexp(lg.flatten(), 0)
    kl = float((w * (torch.log(w.clamp_min(1e-300)) - lg)).sum()); edge = float(w[0].sum() + w[-1].sum() + w[:, 0].sum() + w[:, -1].sum())
    return dict(kl=kl, mean=[float(mu1), float(mu2)], cov=[float(c11), float(c12), float(c22)], edge_mass=edge)


def main(a):
    pr, cond, const = RC.setup(a); n, m, D, D0, d = pr.n, pr.m, pr.D, pr.D0, pr.d; Nw, Nb = m * D0, m * d; t, sg = pr.t, pr.sigma; t0 = time.time(); T = lambda: f'[{time.time() - t0:5.0f}s]'
    DT = pr.x.dtype; idx = torch.tensor([n // 3, n // 2, n - 1], device=DEV)
    assert float((pr.Mz[idx] - pr.Mz[0]).abs().max()) == 0. and float(pr.gz.abs().max()) == 0. and float(pr.base.abs().max()) == 0., 'not the plain-MSE fields'
    Hb = pr.Tm @ pr.Mz[0] @ pr.Tm.T; Hb = .5 * (Hb + Hb.T); h, Vh = torch.linalg.eigh(Hb); h = h.clamp_min(0.); a_ = pr.a; phi0 = pr.phi0
    feats = lambda W: F.gelu(pr.u + sg * pr.x @ W.T, approximate='tanh')

    def Udiff(x):
        W = x[:, :D0]; b = x[:, D0:]; phi = feats(W); v = (phi - phi0) @ a_ + sg * (phi @ b); return .5 * x.square().sum() + .5 * t * ((v @ Hb) * v).sum()

    def hvp(x0, v):
        x = x0.clone().requires_grad_(True)
        with torch.enable_grad():
            g, = torch.autograd.grad(Udiff(x), x, create_graph=True); hv, = torch.autograd.grad((g * v).sum(), x)
        return hv.detach()

    @torch.no_grad()
    def parts(x):
        """x (m, D) -> exact U, S(W), -hl + quad."""
        W = x[:, :D0]; b = x[:, D0:]; phi = feats(W); e = (phi - phi0) @ a_; eH = e @ Hb; A0 = .5 * t * float((eH * e).sum()); kap, Q = torch.linalg.eigh((t * sg ** 2) * (phi.T @ phi))
        Dm = 1. + kap.clamp_min(0.)[:, None] * h[None]; R = Q.T @ ((t * sg) * (phi.T @ eH)) @ Vh; Bt = Q.T @ b @ Vh; hl = .5 * float(Dm.log().sum())
        S = .5 * float(W.square().sum()) + A0 - .5 * float((R.square() / Dm).sum()) + hl; quad = .5 * float((Dm * (Bt + R / Dm).square()).sum())
        return S - hl + quad, S, quad - hl

    # ---- checks at a random point: differentiable energy, Kronecker form, full regression solve, pipeline energy
    with torch.no_grad():
        torch.manual_seed(a.seed); x = torch.randn(m, D, device=DEV, dtype=DT); U1 = float(Udiff(x)); U2, S2, _ = parts(x); c = cond(x[:, :D0].contiguous()); b = x[:, D0:].reshape(-1)
        U3 = .5 * float(x[:, :D0].square().sum()) + const + c['A0'] + float(c['rho'] @ b) + .5 * float(b @ (c['P'] @ b)); S3 = c['S']; del c
        try: U4 = float(pr.U(x[None])[0])
        except Exception as ex: U4 = None; print('pr.U not usable on the joint state:', repr(ex)[:120])
    chk = dict(U_autograd_form=U1, U_kronecker=U2, U_full_regression=U3, U_pipeline=U4, S_kronecker=S2, S_full_regression=S3); print(T(), 'CHECK', json.dumps(chk), flush=True)
    tol = 1e-7 * max(1., abs(U3)); assert abs(U1 - U3) < tol and abs(U2 - U3) < tol and abs(S2 - S3) < tol, 'energy forms disagree'
    out = dict(args=vars(a), check=chk, dims=dict(m=m, D0=D0, d=d), planes=[]); recs = []

    @torch.no_grad()
    def grid_eval(x0, e1, e2, S, Tt, full):
        G1, G2 = len(S), len(Tt); U = torch.zeros(G1, G2, dtype=torch.float64); Sw = torch.zeros_like(U); Hq = torch.zeros_like(U)
        for i in range(G1):
            for j in range(G2):
                u, s_, hq = parts(x0 + float(S[i]) * e1 + float(Tt[j]) * e2); U[i, j] = u; Sw[i, j] = s_; Hq[i, j] = hq
        return (U, Sw, Hq) if full else U

    @torch.no_grad()
    def plane(x0, e1, e2, grid, cgrid=11, maxhw=14., box=None):
        e1 = e1 / e1.norm(); e2 = e2 - (e2 * e1).sum() * e1; e2 = e2 / e2.norm(); lin = lambda c, hw, G: c + hw * torch.linspace(-1, 1, G, dtype=torch.float64)
        de = .25; u = [parts(x0 + p * e1 + q * e2)[0] for p, q in ((0, 0), (de, 0), (-de, 0), (0, de), (0, -de))]; g = [(u[1] - u[2]) / (2 * de), (u[3] - u[4]) / (2 * de)]
        hraw = [(u[1] - 2 * u[0] + u[2]) / de ** 2, (u[3] - 2 * u[0] + u[4]) / de ** 2]; hh = [max(v, .05) for v in hraw]
        c = [max(-6., min(6., -g[i] / hh[i])) for i in range(2)]; hw = [min(maxhw, 4.5 / hh[i] ** .5) for i in range(2)]
        if box is not None: c = [.5 * (box[0] + box[1]), .5 * (box[2] + box[3])]; hw = [.5 * (box[1] - box[0]), .5 * (box[3] - box[2])]
        for it in range(0 if box is not None else 7):
            S = lin(c[0], hw[0], cgrid); Tt = lin(c[1], hw[1], cgrid); Ug = grid_eval(x0, e1, e2, S, Tt, False); mk = (Ug - Ug.min()) < 6.5; ax = [S, Tt]; done = True
            for i in range(2):
                on = mk.any(1 - i); first = bool(on[0]); last = bool(on[-1]); ix = on.nonzero().flatten(); lo, hi = float(ax[i][ix[0]]), float(ax[i][ix[-1]]); sp = 2 * hw[i] / (cgrid - 1)
                if (first or last) and hw[i] < maxhw - 1e-9:
                    hw[i] = min(maxhw, 1.8 * hw[i]); c[i] = c[i] + (.4 * hw[i] if (last and not first) else -.4 * hw[i] if (first and not last) else 0.); done = False
                else:
                    new = max(.6 * (hi - lo) + sp, 1.5 * sp)
                    if not (first or last):
                        if new < .6 * hw[i]: done = False
                        c[i] = .5 * (lo + hi); hw[i] = min(hw[i], new)
            if done: break
        S = lin(c[0], hw[0], grid); Tt = lin(c[1], hw[1], grid); U, Sw, Hq = grid_eval(x0, e1, e2, S, Tt, True); Umin = float(U.min()); dU = U - Umin; mk = dU < 4.5
        return dict(S=S, T=Tt, dU=dU, Sw=Sw, Hq=Hq, e1=e1.cpu(), e2=e2.cpu(), U_min=Umin, U_point=u[0], grad_point=g, curv_point=hraw,
                    open=bool(mk[0].any() | mk[-1].any() | mk[:, 0].any() | mk[:, -1].any()), **slice_stats(S, Tt, dU))

    if a.redo:                                                       # recompute chosen planes of an earlier run on a finer grid / another box (same x0, e1, e2)
        old = torch.load(a.redo, weights_only=False)['planes']; bases = []
        for sp in a.pick.split(','):
            ch, nm = sp.split(':'); q = [p for p in old if p['chain'] == int(ch) and p['name'] == nm][0]
            if a.wide: mS, mT = q['mean']; bx = [min(float(q['S'][0]), -a.margin, mS - a.wide), max(float(q['S'][-1]), a.margin, mS + a.wide), min(float(q['T'][0]), -a.margin, mT - a.wide), max(float(q['T'][-1]), a.margin, mT + a.wide)]
            else: bx = [min(float(q['S'][0]), -a.margin), max(float(q['S'][-1]), a.margin), min(float(q['T'][0]), -a.margin), max(float(q['T'][-1]), a.margin)]   # first run's box, extended to contain the sample
            p = plane(q['x0'].to(DEV).to(DT), q['e1'].to(DEV).to(DT), q['e2'].to(DEV).to(DT), a.G, box=bx); p.update(name=nm, desc=q['desc'], chain=int(ch), x0=q['x0'], hessian=q['hessian']); recs.append(p)
            print(T(), 'PLANE', f'chain {ch}', nm, 'box', [round(v, 2) for v in bx], 'KL to own Gaussian %.3f' % p['kl'], '(first run %.3f)' % q['kl'], 'point above min %.1f' % (p['U_point'] - p['U_min']), flush=True)
        a.bases = ''
    rs = torch.load(f'{a.src}/ref/samples.pt'); gen = torch.Generator(device=DEV); gen.manual_seed(a.seed + 7); rnd = lambda: torch.randn(m, D, device=DEV, dtype=DT, generator=gen)
    def share(v): w = float(v[:, :D0].square().sum() / v.square().sum()); pn = v.square().sum(1) / v.square().sum(); return dict(share_in_W=w, neurons_spread=float(1. / pn.square().sum()), top_neuron=int(pn.argmax()), top_neuron_share=float(pn.max()))
    for ch in [int(v) for v in a.bases.split(',') if v != '']:
        x0 = rs[ch, -1].to(DEV).to(DT); th, Vr = lanczos(lambda v: hvp(x0, v.view(m, D)).reshape(-1), rnd().reshape(-1), a.lanczos); l1 = Vr[0].view(m, D); l2 = Vr[1].view(m, D)
        rq = [float((l * hvp(x0, l)).sum() / l.square().sum()) for l in (l1, l2)]
        hinfo = dict(chain=ch, ritz_lowest=[float(v) for v in th[:5]], ritz_largest=float(th[-1]), rayleigh_l1_l2=rq, l1=share(l1), l2=share(l2)); print(T(), 'HESSIAN', json.dumps(hinfo), flush=True)
        rW = rnd(); rW[:, D0:] = 0; rA = rnd(); rA[:, :D0] = 0
        plist = [('low_12', 'two lowest-curvature directions of the Hessian at this sample', l1, l2), ('low_1_rand', 'lowest-curvature direction at this sample x random direction', l1, rnd()), ('rand_WA', 'random W direction x random readout direction', rW, rA)]
        if a.pairs: plist = [(f'low_{i + 1}{j + 1}', f'lowest-curvature directions {i + 1} and {j + 1} of the Hessian at this sample (Ritz values {float(th[i]):.2f}, {float(th[j]):.2f})', Vr[i].view(m, D), Vr[j].view(m, D)) for i in range(a.pairs) for j in range(i + 1, a.pairs)]
        for nm, desc, e1, e2 in plist:
            if a.planes and nm not in a.planes.split(','): continue
            p = plane(x0, e1, e2, a.G); p.update(name=nm, desc=desc, chain=ch, x0=x0.cpu(), hessian=hinfo); recs.append(p)
            print(T(), 'PLANE', f'chain {ch}', nm, 'box s [%.2f, %.2f] t [%.2f, %.2f]' % (float(p['S'][0]), float(p['S'][-1]), float(p['T'][0]), float(p['T'][-1])), 'KL to own Gaussian %.3f' % p['kl'], 'point above min %.1f' % (p['U_point'] - p['U_min']), 'open' if p['open'] else '', flush=True)
            torch.save(dict(planes=recs, check=chk, args=vars(a)), a.out + '.pt')
    del rs
    # ---- Ansatz and NNGP on the same grids
    kls = lambda dU, Qf: float((torch.softmax(-dU.flatten(), 0) * (torch.log_softmax(-dU.flatten(), 0) - torch.log_softmax(-Qf.flatten(), 0))).sum())
    def onedge(Qf): i, j = divmod(int(Qf.argmin()), Qf.shape[1]); return i in (0, Qf.shape[0] - 1) or j in (0, Qf.shape[1] - 1)
    for p in recs:
        SS, TT = torch.meshgrid(p['S'], p['T'], indexing='ij'); W0 = p['x0'][:, :D0].double(); w1 = p['e1'][:, :D0].double(); w2 = p['e2'][:, :D0].double()
        hw2 = .5 * ((W0 * W0).sum() + SS ** 2 * (w1 * w1).sum() + TT ** 2 * (w2 * w2).sum() + 2 * SS * (W0 * w1).sum() + 2 * TT * (W0 * w2).sum() + 2 * SS * TT * (w1 * w2).sum())
        Qn = hw2 + p['Hq']; p['Q'] = dict(nngp=(Qn - Qn.min())); p['kl_q'] = dict(nngp=kls(p['dU'], Qn)); p['min_on_edge'] = dict(nngp=onedge(Qn))
    for spec in a.q:
        nm, path = spec.split('=', 1); g = torch.load(path, map_location=DEV, weights_only=False); Ls = g['Ls'].double(); mu = g['mu'].double().reshape(-1); ld = float(g['logdet']); del g
        up = float(Ls.tril(-1).abs().max()) == 0. and float(Ls.triu(1).abs().max()) > 0.
        with torch.no_grad():
            for p in recs:
                V3 = torch.stack([p['x0'][:, :D0].reshape(-1).to(DEV).double() - mu, p['e1'][:, :D0].reshape(-1).to(DEV).double(), p['e2'][:, :D0].reshape(-1).to(DEV).double()], 1)
                z = torch.linalg.solve_triangular(Ls, V3, upper=up).cpu(); SS, TT = torch.meshgrid(p['S'], p['T'], indexing='ij'); Gm = z.T @ z
                nl = .5 * (Gm[0, 0] + SS ** 2 * Gm[1, 1] + TT ** 2 * Gm[2, 2] + 2 * SS * Gm[0, 1] + 2 * TT * Gm[0, 2] + 2 * SS * TT * Gm[1, 2]) + ld
                Qf = nl + p['Hq']; p['Q'][nm] = Qf - Qf.min(); p['kl_q'][nm] = kls(p['dU'], Qf); p['min_on_edge'][nm] = onedge(Qf)
        del Ls; print(T(), 'FIT', nm, ' '.join(f"ch{p['chain']}/{p['name']} {p['kl_q'][nm]:.3f}{'(edge)' if p['min_on_edge'][nm] else ''}" for p in recs), flush=True)
    for p in recs:
        out['planes'].append({k: v for k, v in p.items() if not torch.is_tensor(v) and k not in ('Q',)} | dict(box=[float(p['S'][0]), float(p['S'][-1]), float(p['T'][0]), float(p['T'][-1])], point_above_min=p['U_point'] - p['U_min']))
    torch.save(dict(planes=recs, check=chk, args=vars(a)), a.out + '.pt'); out['seconds'] = time.time() - t0; json.dump(out, open(a.out + '.json', 'w'), indent=1)
    for p in out['planes']: print('SUMMARY', f"chain {p['chain']} {p['name']}: own Gaussian {p['kl']:.3f}", ' '.join(f"{k} {v:.3f}{'(edge)' if p['min_on_edge'][k] else ''}" for k, v in p['kl_q'].items()), f"point above min {p['point_above_min']:.1f}", flush=True)
    print('QCRESCENT_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--src', required=True); ap.add_argument('--q', action='append', default=[]); ap.add_argument('--n', type=int, default=65498); ap.add_argument('--beta', type=float, default=3000.); ap.add_argument('--gamma', type=float, default=1000.)
    ap.add_argument('--bases', default='0,5'); ap.add_argument('--planes', default=''); ap.add_argument('--pairs', type=int, default=0); ap.add_argument('--redo', default=''); ap.add_argument('--pick', default=''); ap.add_argument('--wide', type=float, default=0.); ap.add_argument('--margin', type=float, default=1.); ap.add_argument('--G', type=int, default=61); ap.add_argument('--lanczos', type=int, default=160); ap.add_argument('--chunk', type=int, default=512); ap.add_argument('--seed', type=int, default=21)
    main(ap.parse_args())
