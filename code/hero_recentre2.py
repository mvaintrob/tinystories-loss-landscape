"""Is the single Gaussian of the hero picture (rung `lin`) unfairly centred?  NOTEBOOK 15.81, lean and progressive version of hero_recentre.py.

One readout solve costs ~130 curvature passes over the contexts, so: 4 hero posterior samples (last of each chain) and K1 draws W ~ q(W), interleaved,
with a running report after every solve. Recentred Gaussians (joint Gaussians in (W, b), same q(W), same slope as `lin`):
  linc  : mean m_lin(W) + c, precision Pbar = mean_k P_sc(W_k), c = Pbar^-1 mean_k P_sc(W_k) (m_sc(W_k) - m_lin(W_k))
  lin_c : mean m_lin(W) + c, precision P_mu          lin_P : mean m_lin(W), precision Pbar
Posterior side (hero samples): log N_sc - log N_x with (c, Pbar) from all K1 draws. Ansatz side: leave-one-out, draw k scored under the Gaussian fitted
on the other K1 - 1 draws, same readout noise for every rung. Then planes through the hero samples with linc.
Usage: hero_recentre2.py --out <json> --q <W gauss .pt> --ce <dir with ref/samples.pt> --n --beta --gamma [--K1 8 --planes 4]   (env as hero_slice.py)
"""
import argparse, json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cecond as CC
from cecond_ladder import Ladder
from hero_slice import slice_kl
DEV = 'cuda'
X_RUNGS = ('lin', 'lin_c', 'lin_P', 'linc')


@torch.no_grad()
def main(a):
    C = CC.CE(a); pr = C.pr; m, D, D0, d = pr.m, pr.D, pr.D0, pr.d; Nw, Nb = m * D0, m * d; t0 = time.time(); T = lambda: f'[{time.time() - t0:5.0f}s]'
    g = torch.load(a.q, map_location=DEV, weights_only=False); mu = g['mu'].double().reshape(-1); LsW = g['Ls'].double(); del g
    gen = torch.Generator(device=DEV); gen.manual_seed(811); Z = torch.randn(a.K1, Nw, device=DEV, dtype=torch.float64, generator=gen); Wd = [(mu + Z[k] @ LsW.T).view(m, D0).clone() for k in range(a.K1)]; del LsW, Z
    LD = Ladder(C, mu, a); print(T(), 'centre', json.dumps(LD.centre), flush=True); Lmu = LD.L_mu; hmu = LD.hl_mu
    out = dict(args=vars(a), dims=dict(m=m, D0=D0, d=d, Nw=Nw, Nb=Nb), half_logdet_centre=hmu, solves=[], running=[]); save = lambda: json.dump(out, open(a.out, 'w'), indent=1)
    rs = torch.load(f'{a.ce}/ref/samples.pt'); B = rs.shape[0]; nh = min(a.heroes, B)

    def sc_lin(W):
        phi = LD.feat(W); bm, Lm, it = LD._cond(phi); bs, Ls, vg = LD.selfc(phi, bm, Lm); del Lm
        e = a.fd; M0 = mu.view_as(W); dW = W - M0; dF = (LD.fbar(M0 + e * dW) - LD.fbar(M0 - e * dW)) / (2 * e); bl = LD.b_mu - LD.solve(Lmu, dF)
        return bs, Ls, bl, phi, dict(newton=it, vg=vg)

    order = []; kd = 0
    for h in range(nh):
        order.append(('s', h)); 
        for _ in range(-(-a.K1 // nh)):
            if kd < a.K1: order.append(('d', kd)); kd += 1
    order += [('d', k) for k in range(kd, a.K1)]
    R = {}                                                                   # name -> record (big tensors on the CPU)
    wm = lambda V: V @ Lmu                                                   # rows -> whitened by the centre's precision (rows of (Lmu^T v)^T)

    def report():
        names = list(R); Dm = torch.stack([R[n]['dv'] for n in names]).to(DEV); Wh = wm(Dm); nr = Wh.norm(dim=1); G = (Wh @ Wh.T); Cs = G / nr[:, None] / nr[None]
        isd = torch.tensor([n[0] == 'd' for n in names], device=DEV); off = ~torch.eye(len(names), dtype=torch.bool, device=DEV); rep = dict(n_solves=len(names), names=names, norm_centre_metric={n: round(float(x), 3) for n, x in zip(names, nr)})
        for key, mk in (('draw_draw', isd[:, None] & isd[None] & off), ('hero_hero', ~isd[:, None] & ~isd[None] & off), ('hero_draw', ~isd[:, None] & isd[None])):
            if bool(mk.any()): v = Cs[mk]; rep['cos_' + key] = dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()), n=int(mk.sum()))
        if bool(off.any()): rep['common_share_of_sq_norm'] = float(G[off].mean() / G.diagonal().mean())   # unbiased: E<d_i, d_j> / E|d_i|^2 = |common|^2 / (|common|^2 + fluct)
        if int(isd.sum()) >= 1:
            cbar = Dm[isd].mean(0); rep['hero_delta'] = {}
            for n in names:
                if n[0] == 's':
                    Ls = R[n]['Ls'].to(DEV); rep['hero_delta'][n] = dict(lin=float((Ls.T @ R[n]['dv'].to(DEV)).norm()), minus_mean_of_draws=float((Ls.T @ (R[n]['dv'].to(DEV) - cbar)).norm()), n_draws=int(isd.sum())); del Ls
        out['running'].append(rep); print(T(), 'RUNNING', json.dumps(rep), flush=True); save()
        torch.save({n: dict(dv=R[n]['dv'], Pd=R[n]['Pd'], hl=R[n]['hl']) for n in names}, a.out.replace('.json', '_vec.pt'))

    for kind, i in order:
        if kind == 's': x = rs[i, -1].double().to(DEV); W = x[:, :D0].contiguous(); b = x[:, D0:].contiguous()
        else: W = Wd[i]; b = None
        bs, Ls, bl, phi, dg = sc_lin(W); dv = (bs - bl).reshape(-1); hl = float(Ls.diagonal().log().sum()); name = f'{kind}{i}'
        R[name] = dict(dv=dv.cpu(), Pd=(Ls @ (Ls.T @ dv)).cpu(), hl=hl, Ls=Ls.cpu(), bs=bs.cpu(), bl=bl.cpu(), phi=phi.cpu(), W=W.cpu(), b=None if b is None else b.cpu())
        r = dict(name=name, newton=dg['newton'], vg=dg['vg'], half_logdet_sc=hl, delta_lin=float((Ls.T @ dv).norm()))
        if b is not None:
            r['logNsc_minus_logN_lin'] = (hl - .5 * float((Ls.T @ (b - bs).reshape(-1)).square().sum())) - (hmu - .5 * float((Lmu.T @ (b - bl).reshape(-1)).square().sum()))
        out['solves'].append(r); print(T(), 'SOLVE', json.dumps(r), flush=True); del Ls, phi; report()

    # ---- final: (c, Pbar) from all draws; posterior side at the hero samples
    dn = [n for n in R if n[0] == 'd']; hn = [n for n in R if n[0] == 's']; K = len(dn)
    Psum = torch.zeros(Nb, Nb, device=DEV, dtype=torch.float64)
    for n in dn: L = R[n]['Ls'].to(DEV); Psum.addmm_(L, L.T); del L
    Pdsum = torch.stack([R[n]['Pd'] for n in dn]).sum(0).to(DEV)
    def fit(P, Pd):
        L = torch.linalg.cholesky(P); return L, float(L.diagonal().log().sum()), torch.cholesky_solve(Pd[:, None], L)[:, 0]
    Lbar, hbar, c = fit(Psum / K, Pdsum / K); cm = c.view(m, d)
    out['fit'] = dict(K1=K, half_logdet_bar=hbar, half_logdet_centre=hmu, half_logdet_draws=[R[n]['hl'] for n in dn], c_norm_barmetric=float((Lbar.T @ c).norm()), c_norm_centremetric=float((Lmu.T @ c).norm())); print(T(), 'FIT', json.dumps(out['fit']), flush=True)
    def variants(bl, cm_, Lb, hb): return dict(lin=(bl, Lmu, hmu), lin_c=(bl + cm_, Lmu, hmu), lin_P=(bl, Lb, hb), linc=(bl + cm_, Lb, hb))
    out['posterior'] = []
    for n in hn:
        Ls = R[n]['Ls'].to(DEV); bs = R[n]['bs'].to(DEV); bl = R[n]['bl'].to(DEV); b = R[n]['b'].to(DEV); lsc = R[n]['hl'] - .5 * float((Ls.T @ (b - bs).reshape(-1)).square().sum())
        r = dict(name=n, delta_lin=float((Ls.T @ (bs - bl).reshape(-1)).norm()), delta_recentred=float((Ls.T @ (bs - bl - cm).reshape(-1)).norm()), half_logdet_sc=R[n]['hl'])
        for k, (mb, L, h) in variants(bl, cm, Lbar, hbar).items(): r['logNsc_minus_logN_' + k] = lsc - (h - .5 * float((L.T @ (b - mb).reshape(-1)).square().sum()))
        out['posterior'].append(r); print(T(), 'POST', json.dumps(r), flush=True); del Ls
    save()

    # ---- Ansatz side, leave-one-out
    out['draws'] = []; gen2 = torch.Generator(device=DEV); gen2.manual_seed(812)
    for n in dn:
        Lk = R[n]['Ls'].to(DEV); Pk = Lk @ Lk.T; Lb, hb, ck = fit((Psum - Pk) / (K - 1), (Pdsum - R[n]['Pd'].to(DEV)) / (K - 1)); del Pk
        W = R[n]['W'].to(DEV); phi = R[n]['phi'].to(DEV); bs = R[n]['bs'].to(DEV); bl = R[n]['bl'].to(DEV)
        xi = torch.randn(Nb, a.nb // 2, device=DEV, dtype=torch.float64, generator=gen2); xi = torch.cat([xi, -xi], 1); q = .5 * xi.square().sum(0)
        def V(mb, L, h):
            db = torch.linalg.solve_triangular(L.T, xi, upper=True).T.reshape(a.nb, m, d); return sum(C.U(W, phi, mb + db[j])[0] - float(q[j]) + h for j in range(a.nb)) / a.nb
        vs = V(bs, Lk, R[n]['hl']); r = dict(name=n, V_sc=vs, delta_lin=float((Lk.T @ (bs - bl).reshape(-1)).norm()), delta_recentred_loo=float((Lk.T @ (bs - bl - ck.view(m, d)).reshape(-1)).norm()))
        for k, (mb, L, h) in variants(bl, ck.view(m, d), Lb, hb).items(): r['dV_' + k] = V(mb, L, h) - vs
        out['draws'].append(r); print(T(), 'DRAW', json.dumps(r), flush=True); save(); del Lk, Lb, phi
    del Psum
    ms = lambda v: (float(torch.tensor(v).mean()), float(torch.tensor(v).std() / len(v) ** .5) if len(v) > 1 else None)
    S = {}
    for k in X_RUNGS:
        dG = ms([r['dV_' + k] for r in out['draws']]); dE = ms([r['logNsc_minus_logN_' + k] for r in out['posterior']])
        S[k] = dict(dG_vs_sc=dG[0], dG_se=dG[1], Ep_logNsc_minus_logN=dE[0], Ep_se=dE[1], dJ_vs_sc=dG[0] + dE[0], dJ_se=((dG[1] or 0) ** 2 + (dE[1] or 0) ** 2) ** .5)
    S['delta_lin_hero'] = [r['delta_lin'] for r in out['posterior']]; S['delta_recentred_hero'] = [r['delta_recentred'] for r in out['posterior']]; S['delta_recentred_loo_draws'] = ms([r['delta_recentred_loo'] for r in out['draws']])
    out['summary'] = S; print(T(), 'SUMMARY', json.dumps(S), flush=True); save(); torch.save(dict(c=c.cpu(), Lbar=Lbar.cpu(), half_logdet_bar=hbar), a.out.replace('.json', '_fit.pt'))

    # ---- planes through the hero samples: exact / Ansatz / recentred Gaussian (and the old lin for reference)
    out['panels'] = []; gen3 = torch.Generator(device=DEV); gen3.manual_seed(71)
    for n in hn[:a.planes]:
        Ls = R[n]['Ls'].to(DEV); bs = R[n]['bs'].to(DEV); bl = R[n]['bl'].to(DEV); b = R[n]['b'].to(DEV); W = R[n]['W'].to(DEV); phi = R[n]['phi'].to(DEV); wh = lambda v: Ls.T @ v.reshape(-1)
        mc = bl + cm; dv = mc - bs; delta = float(wh(dv).norm()); e1 = dv / delta; v = torch.linalg.solve_triangular(Ls.T, torch.randn(Nb, 1, device=DEV, dtype=torch.float64, generator=gen3), upper=True)[:, 0].view(m, d)
        v = v - float(wh(v) @ wh(e1)) * e1; e2 = v / float(wh(v).norm()); rsd = wh(b - bs); xa, xb = float(rsd @ wh(e1)), float(rsd @ wh(e2))
        qsc = lambda bb: .5 * float(wh(bb - bs).square().sum()); qc = lambda bb: .5 * float((Lbar.T @ (bb - mc).reshape(-1)).square().sum()); ql = lambda bb: .5 * float((Lmu.T @ (bb - bl).reshape(-1)).square().sum())
        lo, hi = -a.lim, max(delta, 0.) + a.lim; sg = torch.linspace(lo, hi, int(round((hi - lo) / a.step)) + 1, dtype=torch.float64); tg = torch.linspace(-a.lim, a.lim, int(round(2 * a.lim / a.step)) + 1, dtype=torch.float64)
        E = torch.zeros(len(sg), len(tg), dtype=torch.float64); Qs = torch.zeros_like(E); Qc = torch.zeros_like(E); Ql = torch.zeros_like(E)
        for i, s_ in enumerate(sg.tolist()):
            for j, t_ in enumerate(tg.tolist()):
                bb = b + (s_ - xa) * e1 + (t_ - xb) * e2; E[i, j] = C.U(W, phi, bb)[0]; Qs[i, j] = qsc(bb); Qc[i, j] = qc(bb); Ql[i, j] = ql(bb)
        rr = lambda G_: [[round(v_, 4) for v_ in row] for row in (G_ - G_.min()).tolist()]
        p = dict(kind='gauss_error', base=n, s=sg.tolist(), t=tg.tolist(), sample_at=[xa, xb], E0=float(E.min()), Qsc0=float(Qs.min()), Qlin0=float(Qc.min()), E=rr(E), Qsc=rr(Qs), Qlin=rr(Qc), Qlin_orig=rr(Ql),
                 kl_sc=slice_kl(E, Qs), kl_lin=slice_kl(E, Qc), kl_lin_orig=slice_kl(E, Ql), delta_sc_sd=delta, delta_old_lin=float(wh(bl - bs).norm()), old_lin_centre_on_axis=float(wh(bl - bs) @ wh(e1)),
                 xlabel="readout direction in which the recentred single Gaussian's prediction for this sample's W is furthest from the Ansatz's", ylabel='a random readout direction')
        out['panels'].append(p); save(); print(T(), 'PANEL', n, 'delta recentred %.3f (old %.3f) slice KL(exact||.) sc %.4f recentred %.4f old-lin %.4f' % (delta, p['delta_old_lin'], p['kl_sc']['kl_exact_q'], p['kl_lin']['kl_exact_q'], p['kl_lin_orig']['kl_exact_q']), flush=True); del Ls, phi
    out['seconds'] = time.time() - t0; save(); print('HERO_RECENTRE_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--q', required=True); ap.add_argument('--ce', required=True); ap.add_argument('--n', type=int, default=65498); ap.add_argument('--beta', type=float, default=30000.); ap.add_argument('--gamma', type=float, default=1e4)
    ap.add_argument('--K1', type=int, default=8); ap.add_argument('--heroes', type=int, default=4); ap.add_argument('--nb', type=int, default=8); ap.add_argument('--planes', type=int, default=4)
    ap.add_argument('--lim', type=float, default=3.5); ap.add_argument('--step', type=float, default=.25); ap.add_argument('--chunk', type=int, default=512); ap.add_argument('--seed', type=int, default=71)
    ap.add_argument('--vg', type=int, default=8); ap.add_argument('--nxi', type=int, default=16); ap.add_argument('--vgtol', type=float, default=.05); ap.add_argument('--vgeta', type=float, default=.5); ap.add_argument('--fd', type=float, default=1e-2)
    main(ap.parse_args())
