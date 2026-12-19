"""Exact joint (W, A) true-CE posterior against the Ansatz itself (not a single Gaussian) on 2-D planes and at posterior samples.

Ansaetze, all with the same fitted q(W):   q(W, b) = q(W) x N(b; m(W), H(W)^-1)
  sc     : Newton to the readout mode, then self-consistent Gaussian (the Ansatz of the tables).
  ref_sc : best closed form of the ladder (15.21): CE expanded to second order at one fixed readout point, m = -H(W)^-1 g(W), one inversion per W.
  mode   : Newton to the mode, curvature there (no averaging).
Planes. Base point x_i = (W_i, b_i): a posterior sample (typical point), or the Ansatz centre. Axis s: a direction in W, in units of the SLICE s.d.
of the fitted W Gaussian (|Ls^-1 v| = 1). Axis t: the readout direction along which the exact conditional mode moves when W moves along v
(mode(W_i + v) - mode(W_i - v)), in units of the slice s.d. of the sc conditional at W_i. On the plane: exact energy U(W, b) and -log q for each
Ansatz, both up to constants. These are SLICES (all other coordinates fixed at the base point), i.e. conditional densities of (s, t) given the rest.
Also: a readout-only plane at W_i (two response directions), and planes stored by cubic_dirs.py (--cubic, base = its x0).
Residuals: at N posterior samples, xi = L(W_i)^T (b_i - m(W_i)) (N(0, I) under each Ansatz's conditional): |xi|^2 / Nb, V = U + log q, and
standardized projections c^T (b_i - m) / |L^-1 c| on fixed readout directions (random, stiffest of the centre's precision, response directions).
Context-count scan (--scan n1,n2,...; TS_PREP must be the pool file): on every plane the exact energy is also evaluated with the mean CE over
the first n_k pool contexts (cumulative CE sums stored, so disjoint blocks follow by differences). The Ansatz uses --n contexts for its conditional.
--defs <pt>: reuse the base points and directions written by an earlier run (<out>.defs.pt), so that two runs (e.g. conditionals on different
context counts) draw the SAME planes. W direction 'rel': a random direction in the data-constrained subspace of the fitted W Gaussian
(eigen-directions of its covariance weighted by 1 - variance / prior variance), i.e. generic but not prior-aligned.
Output: one JSON (plot with ansatz_slices_plot.py / pool_slices_plot.py, which need only numpy + matplotlib).
Usage: ansatz_slices.py --out <json> --q <W gauss .pt> --ce <dir with ref/samples.pt> --n --beta --gamma [--bases s0,s3,centre] [--wdirs shift,stiff,rand]
       [--ns 9 --slim 3 --nt 25 --tlim 4] [--resid 16] [--cubic cubic_dirs.pt --names a,b] [--vg 8 --nxi 16]      (env as for cecond.py)
"""
import argparse, json, os, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cecond as CC
from cecond_ladder import Ladder
DEV = 'cuda'
KS = ('sc', 'ref_sc', 'mode')


class Lean(Ladder):
    """Ladder keeping only the self-consistent reference (the one 'ref_sc' needs): 2 x n x d x d fewer doubles, for large n."""
    def __init__(s, C, mu, a):
        s.C = C; s.a = a; pr = C.pr; s.pr = pr; s.m, s.d, s.t, s.sg = C.m, C.d, pr.t, pr.sigma; s.mu = mu
        nx = a.nxi; gen = torch.Generator(device=DEV); gen.manual_seed(4242); xi = torch.randn(C.Nb, nx // 2, device=DEV, generator=gen); s.xi = torch.cat([xi, -xi], 1)   # as Ladder
        phi = s.feat(mu.view(s.m, -1)); b, L, _ = s._cond(phi); s.b_mode_mu = b
        bs, Ls, _ = s.selfc(phi, b, L); vs = phi @ (pr.a + s.sg * bs) - C.e0; gb, Mb = s.avg(phi, bs, Ls, True); s.ref = dict(sc=(vs, gb, Mb))
        s.b_mu, s.L_mu, s.hl_mu = bs, Ls, float(Ls.diagonal().log().sum()); s.db_mu = torch.linalg.solve_triangular(Ls.T, s.xi, upper=True).T.reshape(nx, s.m, s.d)
        s.centre = dict(mode_minus_sc_rms=float((b - bs).square().mean().sqrt()), b_sc_rms=float(bs.square().mean().sqrt()))


def main(a):
    C = CC.CE(a); pr = C.pr; m, D, D0, d = pr.m, pr.D, pr.D0, pr.d; Nw, Nb = m * D0, m * d; t0 = time.time(); T = lambda: f'[{time.time() - t0:5.0f}s]'
    g = torch.load(a.q, map_location=DEV, weights_only=False); Ls = g['Ls'].double(); mu = g['mu'].double().reshape(-1); ld = float(g['logdet']); up = float(Ls.tril(-1).abs().max()) == 0. and float(Ls.triu(1).abs().max()) > 0.
    wh = lambda v: torch.linalg.solve_triangular(Ls, v.reshape(-1, 1), upper=up)[:, 0]              # whitening of the fitted W Gaussian
    nlq = lambda W: .5 * float(wh(W.reshape(-1) - mu).square().sum()) + ld
    with torch.no_grad(): LD = (Lean if a.lean else Ladder)(C, mu, a)
    print(T(), 'centre', json.dumps(LD.centre), flush=True); out = dict(args=vars(a), centre=LD.centre, panels=[], dims=dict(m=m, D0=D0, d=d, Nw=Nw, Nb=Nb)); nsolve = [0]
    save = lambda: json.dump(out, open(a.out, 'w'))

    @torch.no_grad()
    def two(W):
        phi = LD.feat(W); bm, Lm, it = LD._cond(phi); bs, Lsc, k = LD.selfc(phi, bm, Lm); br, Lr = LD.twin(phi, 'sc'); nsolve[0] += 1
        return dict(sc=(bs, Lsc), ref_sc=(br, Lr), mode=(bm, Lm)), phi, dict(newton=it, vg_iters=k)

    @torch.no_grad()
    def mode(W): return LD._cond(LD.feat(W))[0]

    if a.check:
        with torch.no_grad():
            torch.manual_seed(a.seed); W0 = (mu + torch.randn(Nw, device=DEV, dtype=torch.float64) @ Ls.T).view(m, D0); c = C.cond(W0); r, _, _ = two(W0)
            out['check'] = dict(sc_mean_vs_cecond=float((r['sc'][0] - c['mb']).abs().max()), sc_chol_vs_cecond=float((r['sc'][1] - c['L']).abs().max()),
                                ref_sc_at_centre_rms_diff=float((LD.twin(LD.feat(mu.view(m, D0)), 'sc')[0] - LD.b_mu).square().mean().sqrt())); del c, r
        print(T(), 'CHECK', json.dumps(out['check']), flush=True); assert out['check']['sc_mean_vs_cecond'] < 1e-8 and out['check']['sc_chol_vs_cecond'] < 1e-8

    # ---- W directions, each scaled to one slice s.d. of the fitted W Gaussian
    WD = {}; info = {}
    def unit(v): v = v.reshape(-1); return (v / wh(v).norm()).view(m, D0)
    for nm in [x for x in a.wdirs.split(',') if x]:
        if nm == 'shift': v = mu.clone(); info[nm] = 'trained weights → Ansatz centre'
        elif nm == 'stiff':
            w, Q = torch.linalg.eigh(Ls @ Ls.T); v = Q[:, 0].clone(); info[nm] = 'most data-constrained W direction (variance %.3f of the prior)' % float(w[0]); out['W_var_range'] = [float(w[0]), float(w[-1])]; del w, Q
        elif nm == 'neuron':
            j = int(mu.view(m, D0).norm(dim=1).argmax()); v = torch.zeros(m, D0, device=DEV, dtype=torch.float64); v[j] = mu.view(m, D0)[j]; info[nm] = 'incoming weights of neuron %d (largest shift), along its shift' % j
        elif nm.startswith('rel'):
            w, Q = torch.linalg.eigh(Ls @ Ls.T); gen = torch.Generator(device=DEV); gen.manual_seed(2000 + len(nm)); wt = (1. - w).clamp(min=0.); v = Q @ (wt * torch.randn(Nw, device=DEV, dtype=torch.float64, generator=gen))
            eff = float(wt.square().sum() ** 2 / wt.pow(4).sum()); info[nm] = 'random direction in the data-constrained W subspace'; out['rel_dir'] = dict(effective_dims=eff, weights_ge_0p1=int((wt >= .1).sum()), weights_ge_0p3=int((wt >= .3).sum())); del w, Q
        elif nm.startswith('rand'): gen = torch.Generator(device=DEV); gen.manual_seed(1000 + len(nm)); v = torch.randn(Nw, device=DEV, dtype=torch.float64, generator=gen) @ Ls.T; info[nm] = 'random W direction'
        else: raise ValueError(nm)
        WD[nm] = unit(v); print(T(), 'W direction', nm, info[nm], '| prior-whitened length of one slice s.d.: %.4f' % float(WD[nm].norm()), flush=True)
    mvar = lambda v: float((Ls.T @ (v.reshape(-1) / v.norm())).square().sum())                   # marginal variance along v under q(W) (covariance Ls Ls^T), prior = 1
    DEFS = torch.load(a.defs, map_location=DEV) if a.defs else None
    if DEFS:
        for k in WD: assert float((WD[k] - DEFS['WD'][k]).abs().max()) < 1e-9, k                    # same q(W), same directions
    out['wdirs'] = {k: dict(label=info[k], length=float(v.norm()), marginal_var=mvar(v)) for k, v in WD.items()}; newdefs = dict(WD={k: v.clone() for k, v in WD.items()}, bases={})

    # ---- base points
    rs = torch.load(f'{a.ce}/ref/samples.pt'); B, Sn = rs.shape[:2]; bases = {}
    for nm in [x for x in a.bases.split(',') if x and x != 'none']:
        if nm == 'centre': bases[nm] = (mu.view(m, D0).clone(), LD.b_mu.clone(), 'Ansatz centre')
        else: c_ = int(nm[1:]); x = rs[c_, -1].double().to(DEV); bases[nm] = (x[:, :D0].contiguous(), x[:, D0:].contiguous(), 'posterior sample (chain %d, last)' % c_)

    @torch.no_grad()
    def plane(Wb, bb, uW, ub, vb, sg, tg, cache=None, noE=False):
        """Grid over s (moves W by uW and the readout by ub) and t (moves the readout by vb): exact U and -log q per Ansatz. One solve per s."""
        E = torch.zeros(len(sg), len(tg), dtype=torch.float64); Q = {k: torch.zeros(len(sg), len(tg), dtype=torch.float64) for k in KS}; mt = {k: [] for k in KS}; ce = torch.zeros(len(sg), len(tg), dtype=torch.float64)
        fixW = float(uW.abs().max()) == 0.; rfix = None
        for i, s in enumerate(sg.tolist()):
            W = Wb + s * uW; b0 = bb + s * ub
            if cache is not None and abs(s) < 1e-12: r, phi = cache
            elif fixW and i: r, phi = rfix
            else: r, phi, _ = two(W)
            if fixW: rfix = (r, phi)
            nl = nlq(W)
            for j, t in enumerate(tg.tolist() if not noE else []): E[i, j], ce[i, j] = C.U(W, phi, b0 + t * vb)
            for k in KS:
                mb, L = r[k]; r0 = L.T @ (b0 - mb).reshape(-1); r1 = L.T @ vb.reshape(-1); hl = float(L.diagonal().log().sum())
                Q[k][i] = (nl - hl + .5 * (r0[None] + tg.to(DEV)[:, None] * r1[None]).square().sum(1)).cpu(); mt[k].append(float(-(r0 @ r1) / (r1 @ r1)))   # conditional centre along t
            del r
        return E, Q, mt, ce

    SC = None
    if a.scan:
        bnd = sorted(int(x) for x in a.scan.split(',')); full = lambda v: v if v._base is None else v._base     # Problem slices the file's tensors: the views' bases are the whole pool
        SC = dict(b=bnd, x=full(pr.x), u=full(pr.u), h=full(pr.h), y=full(pr.y)); assert len(SC['x']) >= bnd[-1] and C.n in bnd, (len(SC['x']), bnd, C.n)
        assert all(len(SC[k]) == len(SC['x']) for k in 'uhy') and torch.equal(SC['x'][:C.n], pr.x) and torch.equal(SC['y'][:C.n], pr.y); out['scan_bounds'] = bnd; Vn = pr.Um.shape[1]; chk = [0.]

    @torch.no_grad()
    def scan(W, bs):
        """W (m, D0), bs (S, m, d) -> cumulative CE sums over the first bnd[k] pool contexts, (K, S)."""
        S_ = len(bs); cb = max(32, int(a.scan_cap // (S_ * Vn))); acc = torch.zeros(S_, device=DEV); res = []; lo = 0; A_ = pr.a[None] + pr.sigma * bs
        for hi in SC['b']:
            for c0 in range(lo, hi, cb):
                c1 = min(hi, c0 + cb); u = SC['u'][c0:c1]; ph = F.gelu(u + pr.sigma * SC['x'][c0:c1] @ W.T, approximate='tanh'); e0 = F.gelu(u, approximate='tanh') @ pr.a
                lg = pr.ln(SC['h'][c0:c1][None] + (torch.einsum('nm,smd->snd', ph, A_) - e0[None]) @ pr.V.T) @ pr.Um
                acc += (lg.logsumexp(-1) - lg.gather(-1, SC['y'][c0:c1][None, :, None].expand(S_, -1, 1))[..., 0]).sum(1); del lg
            res.append(acc.clone()); lo = hi
        return torch.stack(res).cpu()

    @torch.no_grad()
    def exact(Wb, bb, uW, ub, vb, sg, tg):
        """Exact side of a plane: U on the --n contexts, the prior part, and (with --scan) cumulative CE sums over nested pool prefixes."""
        E = torch.zeros(len(sg), len(tg), dtype=torch.float64); ce = torch.zeros_like(E); pri = torch.zeros_like(E); cum = []; tgd = tg.to(DEV)
        for i, s in enumerate(sg.tolist()):
            W = Wb + s * uW; b0 = bb + s * ub; phi = LD.feat(W); bs = b0[None] + tgd[:, None, None] * vb[None]
            for j in range(len(tg)): E[i, j], ce[i, j] = C.U(W, phi, bs[j])
            pri[i] = (.5 * float(W.square().sum()) + .5 * bs.square().sum((1, 2))).cpu(); del phi
            if SC is not None: cum.append(scan(W, bs))
        ex = dict(E=E, ce=ce, prior=pri, cum=torch.stack(cum, 1) if cum else None)
        if SC is not None:
            chk[0] = max(chk[0], float((pri + pr.t * ex['cum'][SC['b'].index(C.n)] - E).abs().max())); assert chk[0] < 1e-5, chk[0]; out['scan_check_max_abs_diff'] = chk[0]
        return ex

    def packE(ex, sg, tg, **kw):
        E = ex['E']; p = dict(s=sg.tolist(), t=tg.tolist(), E0=float(E.min()), E=[[round(x, 4) for x in row] for row in (E - E.min()).tolist()], ce=[[round(x, 6) for x in row] for row in ex['ce'].tolist()],
                              prior=[[round(x, 4) for x in row] for row in ex['prior'].tolist()], **kw)
        if ex['cum'] is not None: p['cum'] = [[[round(x, 5) for x in row] for row in k_] for k_ in ex['cum'].tolist()]
        return p

    def packQ(Q, mt): return dict(centre_t=mt, Q0={k: float(Q[k].min()) for k in KS}, Q={k: [[round(x, 4) for x in row] for row in (Q[k] - Q[k].min()).tolist()] for k in KS})

    def pack(E, Q, mt, ce, sg, tg, **kw):
        p = dict(s=sg.tolist(), t=tg.tolist(), E0=float(E.min()), E=[[round(x, 4) for x in row] for row in (E - E.min()).tolist()], centre_t=mt, ce=[[round(x, 6) for x in row] for row in ce.tolist()], **kw)
        p['Q0'] = {k: float(Q[k].min()) for k in KS}; p['Q'] = {k: [[round(x, 4) for x in row] for row in (Q[k] - Q[k].min()).tolist()] for k in KS}; return p

    sg = torch.linspace(-a.slim, a.slim, a.ns, dtype=torch.float64); tg = torch.linspace(-a.tlim, a.tlim, a.nt, dtype=torch.float64); assert a.ns % 2 == 1
    for bn, (Wb, bb, blab) in bases.items():
        with torch.no_grad():
            df = DEFS['bases'][bn] if DEFS else None
            if df: assert float((df['Wb'] - Wb).abs().max()) == 0. and float((df['bb'] - bb).abs().max()) == 0., bn
            r, phi, dg = two(Wb); Lb = r['sc'][1]; ipr = lambda x, y: float((Lb.T @ x.reshape(-1)) @ (Lb.T @ y.reshape(-1))); resp = {}; rsz = {}; pend = []
            xi = {k: Lk.T @ (bb - mk).reshape(-1) for k, (mk, Lk) in r.items()}; base_info = dict(xi2_over_Nb={k: float(v.square().sum()) / Nb for k, v in xi.items()}, newton=dg['newton'], vg_iters=dg['vg_iters'], whitened_W_dist2_over_Nw=float(wh(Wb.reshape(-1) - mu).square().sum()) / Nw)
            print(T(), 'BASE', bn, blab, json.dumps(base_info), flush=True)
            for wn, v in WD.items():                                                      # exact side (cheap) for all planes first: usable before the solves finish
                if df: resp[wn] = df['resp'][wn]; rsz[wn] = df['rsz'][wn]
                else: db = mode(Wb + v) - mode(Wb - v); nrm = ipr(db, db) ** .5; resp[wn] = db / nrm; rsz[wn] = .5 * nrm
                ex = exact(Wb, bb, v, torch.zeros_like(bb), resp[wn], sg, tg)
                p = packE(ex, sg, tg, kind='W_readout', base=bn, base_label=blab, base_info=base_info, wdir=wn, xlabel='W: ' + info[wn], ylabel='readout: direction in which the conditional mode moves with this W direction',
                          response_size=rsz[wn], resp_norm_in_this_conditional=ipr(resp[wn], resp[wn]) ** .5); out['panels'].append(p); pend.append((p, wn, v)); save()
                print(T(), 'EXACT', bn, wn, 'mode moves %.2f conditional s.d. per W slice s.d.' % rsz[wn], 'scan check', out.get('scan_check_max_abs_diff'), flush=True)
            names = list(WD); e1 = e2 = None
            if len(names) >= 2 and a.rr:                                                  # readout-only plane at W_i: two response directions, orthonormal in the sc conditional's metric
                if df: e1, e2 = df['e1'], df['e2']
                else: e1 = resp[names[0]]; e2 = resp[names[1]] - ipr(resp[names[1]], e1) * e1; e2 = e2 / ipr(e2, e2) ** .5
            newdefs['bases'][bn] = dict(Wb=Wb.clone(), bb=bb.clone(), resp=dict(resp), rsz=dict(rsz), e1=e1, e2=e2); torch.save(newdefs, a.out.replace('.json', '') + '.defs.pt')
            for p, wn, v in ([] if a.exact_only else pend):
                _, Q, mt, _ = plane(Wb, bb, v, torch.zeros_like(bb), resp[wn], sg, tg, cache=(r, phi), noE=True); p.update(packQ(Q, mt)); save()
                print(T(), 'PANEL', bn, wn, 'mode moves %.2f conditional s.d. per W slice s.d.' % rsz[wn], 'solves', nsolve[0], flush=True)
            if e1 is not None:
                tg2 = torch.linspace(-a.tlim, a.tlim, a.nt2 or a.nt, dtype=torch.float64); ex = exact(Wb, bb, torch.zeros_like(Wb), e1, e2, tg2, tg2); Q = {}
                nl = nlq(Wb); S_, T_ = torch.meshgrid(tg2.to(DEV), tg2.to(DEV), indexing='ij'); mt = {}
                for k in KS:
                    mb, L = r[k]; r0 = L.T @ (bb - mb).reshape(-1); r1 = L.T @ e1.reshape(-1); r2 = L.T @ e2.reshape(-1); hl = float(L.diagonal().log().sum())
                    Q[k] = (nl - hl + .5 * (r0[None, None] + S_[:, :, None] * r1[None, None] + T_[:, :, None] * r2[None, None]).square().sum(2)).cpu()
                    G2 = torch.stack([torch.stack([r1 @ r1, r1 @ r2]), torch.stack([r1 @ r2, r2 @ r2])]); mt[k] = torch.linalg.solve(G2, -torch.stack([r0 @ r1, r0 @ r2])).tolist()
                p = packE(ex, tg2, tg2, kind='readout_readout', base=bn, base_label=blab, base_info=base_info, xlabel='readout: response to "%s"' % names[0], ylabel='readout: response to "%s" (orthogonalized)' % names[1]); p.update(packQ(Q, mt))
                out['panels'].append(p); save(); print(T(), 'PANEL', bn, 'readout-readout', flush=True)
            del r, Lb

    # ---- planes of cubic_dirs.py (the planes of the earlier level-set figures), base = its x0
    if a.cubic:
        sv = torch.load(a.cubic, map_location=DEV); x0 = sv['x0'].double(); XD = {n_: (u.double(), v.double()) for n_, u, v in sv['xdirs']}; gc = torch.linspace(-a.clim, a.clim, a.nc, dtype=torch.float64); gt = torch.linspace(-a.clim, a.clim, a.nt, dtype=torch.float64)
        for nm in [x for x in a.names.split(',') if x]:
            u, v = XD[nm]; uw, vw = float(u[:, :D0].abs().max()) > 0, float(v[:, :D0].abs().max()) > 0
            if uw and vw: print('SKIP', nm, '(both directions move W)', flush=True); continue
            sw = vw and not uw
            if sw: u, v = v, u
            E, Q, mt, ce = plane(x0[:, :D0].contiguous(), x0[:, D0:].contiguous(), u[:, :D0].contiguous(), u[:, D0:].contiguous(), v[:, D0:].contiguous(), gc, gt)
            out['panels'].append(pack(E, Q, mt, ce, gc, gt, kind='cubic', base='x0', base_label='centre of the earlier figures (W mean of the fit, readout at its sample mean)', name=nm, swapped=sw,
                                      xlabel=('direction c' if sw else 'direction a') + (' (moves W)' if uw or vw else ''), ylabel='direction a' if sw else 'direction c')); save(); print(T(), 'PANEL cubic', nm, 'swapped', sw, 'solves', nsolve[0], flush=True)

    # ---- residuals at posterior samples
    if a.resid:
        with torch.no_grad():
            gen = torch.Generator(device=DEV); gen.manual_seed(77); cols = [torch.randn(Nb, 8, device=DEV, dtype=torch.float64, generator=gen)]; labs = ['random'] * 8
            w, Qh = torch.linalg.eigh(LD.L_mu @ LD.L_mu.T); cols.append(Qh[:, -8:].clone()); labs += ['stiffest readout directions at the centre'] * 8; out['centre_precision_range'] = [float(w[0]), float(w[-1])]; del w, Qh
            for wn, v in WD.items(): cols.append((mode(mu.view(m, D0) + v) - mode(mu.view(m, D0) - v)).reshape(-1, 1)); labs.append('response to W "%s" at the centre' % wn)
            Cd = torch.cat(cols, 1); Cd = Cd / Cd.norm(dim=0, keepdim=True); keep = torch.arange(Sn // 4, Sn); per = max(1, a.resid // B)
            Xp = rs[:, keep[torch.linspace(0, len(keep) - 1, per).round().long()]].reshape(-1, m, D).double().to(DEV); R = dict(labels=labs, chains=B, per_chain=per, xi2_over_Nb={k: [] for k in KS}, V={k: [] for k in KS}, z={k: [] for k in KS}, ce=[], newton=[], vg_iters=[])
            for j in range(len(Xp)):
                W = Xp[j, :, :D0].contiguous(); b = Xp[j, :, D0:]; r, phi, dg = two(W); u, l = C.U(W, phi, b); nl = nlq(W); R['ce'].append(l); R['newton'].append(dg['newton']); R['vg_iters'].append(dg['vg_iters'])
                for k in KS:
                    mb, L = r[k]; x = L.T @ (b - mb).reshape(-1); x2 = float(x.square().sum()); R['xi2_over_Nb'][k].append(x2 / Nb); R['V'][k].append(u - .5 * x2 + float(L.diagonal().log().sum()) - nl)
                    R['z'][k].append([round(float(q_), 4) for q_ in (Cd.T @ (b - mb).reshape(-1)) / torch.linalg.solve_triangular(L, Cd, upper=False).norm(dim=0)])
                del r; out['resid'] = R; save()
                if j % 4 == 3: print(T(), 'resid sample %d/%d' % (j + 1, len(Xp)), ' '.join('%s xi2/Nb %.4f V %.2f' % (k, R['xi2_over_Nb'][k][-1], R['V'][k][-1]) for k in KS), flush=True)
    out['solves'] = nsolve[0]; out['seconds'] = time.time() - t0; save(); print('SLICES_DONE', nsolve[0], 'solves', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--q', required=True); ap.add_argument('--ce', required=True); ap.add_argument('--n', type=int, default=16384); ap.add_argument('--beta', type=float, default=3000.); ap.add_argument('--gamma', type=float, default=1e4)
    ap.add_argument('--bases', default='s0,s4'); ap.add_argument('--wdirs', default='shift,stiff,rand'); ap.add_argument('--ns', type=int, default=9); ap.add_argument('--slim', type=float, default=3.); ap.add_argument('--nt', type=int, default=25); ap.add_argument('--tlim', type=float, default=4.)
    ap.add_argument('--rr', type=int, default=1); ap.add_argument('--resid', type=int, default=0); ap.add_argument('--cubic', default=''); ap.add_argument('--names', default=''); ap.add_argument('--nc', type=int, default=15); ap.add_argument('--clim', type=float, default=3.5)
    ap.add_argument('--scan', default=''); ap.add_argument('--scan-cap', type=float, default=2e8); ap.add_argument('--defs', default=''); ap.add_argument('--lean', type=int, default=0); ap.add_argument('--exact-only', type=int, default=0); ap.add_argument('--nt2', type=int, default=0)
    ap.add_argument('--check', type=int, default=0); ap.add_argument('--chunk', type=int, default=512); ap.add_argument('--seed', type=int, default=71)
    ap.add_argument('--vg', type=int, default=8); ap.add_argument('--nxi', type=int, default=16); ap.add_argument('--vgtol', type=float, default=.05); ap.add_argument('--vgeta', type=float, default=.5); ap.add_argument('--fd', type=float, default=1e-2)
    main(ap.parse_args())
