"""Slices and scores for a quadratic loss centred at the trained model (klq / mse fields via TS_RECENTER), LayerNorm-free last block, joint (W, A).
17 Dec 2026, NOTEBOOK 15.74. The loss is quadratic in the block output, so the readout given W is exactly Gaussian (regcond.cond):
  exact joint energy         U(W, b)   = S(W) - hl(W) + |L(W)^T (b - m(W))|^2 / 2
  Ansatz 'sc'                -log q    = nlq(W) - hl(W) + (same)                     q(W) = fitted Gaussian on W (regdense / regfit)
  NNGP 'ref_sc'              -log q    = |W|^2/2 - hl(W) + (same)                    prior on W x exact readout
  single Gaussian 'lin'      -log q    = nlq(W) - hl(mu) + |L(mu)^T (b - m(mu) - J (W - mu))|^2 / 2     J = dm/dW at the centre mu (finite differences); NOT optimised
  Laplace 'lap'              -log q    = x^T Hess U(0) x / 2                         second-order expansion at the trained weights (the exact mode of these losses)
Every plane moves W along ONE direction dW (coordinate s) and the readout along one direction db (coordinate t), so each curve is exactly
quadratic in t at fixed s and is stored as per-s coefficients.

Parts (--do):
  screen : single-neuron rescaling planes for ALL neurons, exact, no solves: incoming row and bias of neuron j x (1 + s), readout row x (1 + t).
           E_j(s, t) = e0(s) + e1(s) t + e2(s) t^2 / 2 on a log-spaced s grid, for every data set (sample sizes, a disjoint sample, a larger block).
           Slice non-Gaussianity KL(slice || Gaussian with the same mean and covariance) per neuron.
  score  : summed KL J = E_q[V] - E_p[V] for sc, ref_sc and lin; free energy by the acceptance-ratio estimate.
  panels : the curves above on (a) rescaling planes of the worst and the median neurons, (b) generic planes through typical points:
           W direction rand / stiff / centre->sample, readout axis = direction in which the conditional mean responds (or the single Gaussian's miss).
Usage: q_slices.py --out <prefix> --src <cell dir with ref/samples.pt> --q <W gauss .pt> --loss klq|mse --n --beta --gamma [--pool prepared_pool.pt]
       (env as for regcond.py with TS_RECENTER set)
"""
import argparse, json, math, os, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regcond as RC
DEV = 'cuda'
gelu = lambda v: F.gelu(v, approximate='tanh')


def slice_stats(s, e):
    """s (ns,), e (m, ns, 3) -> per-neuron statistics of the slice density exp(-(e0 + e1 t + e2 t^2/2)) on the (s, t) plane."""
    e0, e1, e2 = e.unbind(-1); f = e0 - e1.square() / (2 * e2) + .5 * e2.log(); f = f - f.min(1, keepdim=True).values; w = (-f).exp()
    ds = torch.empty_like(s); ds[1:-1] = .5 * (s[2:] - s[:-2]); ds[0] = .5 * (s[1] - s[0]); ds[-1] = .5 * (s[-1] - s[-2])
    Z = (w * ds).sum(1, keepdim=True); p = w * ds / Z; ts = -e1 / e2; vt = 1 / e2
    ms = (p * s).sum(1); vs = (p * (s - ms[:, None]).square()).sum(1); mt = (p * ts).sum(1); vtt = (p * (vt + ts.square())).sum(1) - mt.square(); cst = (p * s * ts).sum(1) - ms * mt
    H = (p * (f + Z.log())).sum(1) + (p * .5 * (2 * math.pi * math.e * vt).log()).sum(1); HG = .5 * ((2 * math.pi * math.e) ** 2 * (vs * vtt - cst.square())).log()
    cdf = p.cumsum(1); qs = {}
    for nm, lv in (('q001', .001), ('q025', .025), ('q50', .5), ('q975', .975), ('q999', .999)):
        qs[nm] = s[(cdf < lv).sum(1).clamp(max=len(s) - 1)]
    ar = torch.arange(len(e), device=e.device); ilo = (cdf < .005).sum(1).clamp(max=len(s) - 1); ihi = (cdf < .995).sum(1).clamp(max=len(s) - 1); wid = (p * vt.sqrt()).sum(1)
    sl = ((p * s * ts).sum(1) - ms * (p * ts).sum(1)) / vs; res = ts - (p * ts).sum(1, keepdim=True) - sl[:, None] * (s - ms[:, None])          # floor minus its weighted straight-line fit
    inside = (cdf > .005) & (cdf < .995); bend = (res.abs() * inside).max(1).values / wid
    return dict(ng=HG - H, mean_s=ms, sd_s=vs.sqrt(), mean_t=mt, sd_t=vtt.sqrt(), corr=cst / (vs * vtt).sqrt(), edge_mass=torch.maximum(p[:, 0], p[:, -1]), width_t=wid,
                floor_travel=(ts[ar, ihi] - ts[ar, ilo]).abs() / wid, bend=bend, **qs)


def main(a):
    pr, cond, const = RC.setup(a); m, D, D0, d = pr.m, pr.D, pr.D0, pr.d; Nw, Nb = m * D0, m * d; n = pr.n; sg = pr.sigma; beta = pr.beta; t0 = time.time(); T = lambda: f'[{time.time() - t0:6.0f}s]'
    do = set(a.do.split(',')); out = dict(args=vars(a), loss=a.loss, dims=dict(m=m, D0=D0, d=d, Nw=Nw, Nb=Nb, n=n), sigma=sg, panels=[]); nsolve = [0]

    def save():
        out['solves'] = nsolve[0]; out['seconds'] = time.time() - t0; json.dump(out, open(a.out + '.json.tmp', 'w')); os.replace(a.out + '.json.tmp', a.out + '.json')
    g = torch.load(a.q, map_location=DEV, weights_only=False); Ls = g['Ls'].double(); assert Ls.shape[0] == Nw; mu = g['mu'].double().reshape(-1); ld = float(g['logdet']); up = float(Ls.tril(-1).abs().max()) == 0. and float(Ls.triu(1).abs().max()) > 0.
    out['q_iters'] = g.get('iters'); del g; muW = mu.view(m, D0)
    wh = lambda v: torch.linalg.solve_triangular(Ls, v.reshape(-1, 1), upper=up)[:, 0]; nlq = lambda W: .5 * float(wh(W.reshape(-1) - mu).square().sum()) + ld

    def at(W, keepL=True):
        r = cond(W); nsolve[0] += 1; r.pop('P', None); r.pop('rho', None); L = r.pop('L')
        return dict(S=r['S'], hl=r['half_logdet_P'], mb=r['mb'].view(m, d).clone(), L=L if keepL else None)

    # ---- trained weights in prior units, checks of the regression form
    sol = torch.linalg.lstsq(pr.x, pr.u).solution; w0 = sol.T.contiguous(); a0 = pr.a; out['w0_residual'] = float((pr.x @ sol - pr.u).norm() / pr.u.norm())
    torch.manual_seed(a.seed); W = torch.randn(m, D0, device=DEV); b = torch.randn(m, d, device=DEV); c = at(W)
    with torch.no_grad(): Up = float(pr.U(torch.cat([W, b], 1)[None])[0])
    Uh = c['S'] - c['hl'] + .5 * float((c['L'].T @ (b - c['mb']).reshape(-1)).square().sum()); out['check_regression'] = dict(U_pipeline=Up, U_here=Uh, abs_diff=abs(Up - Uh)); print(T(), 'CHECK regression form', json.dumps(out['check_regression']), flush=True)
    assert abs(Up - Uh) < 1e-6 * max(1., abs(Up)); del c
    out['seconds_per_solve_first'] = time.time() - t0

    # ---- data sets: the cell's contexts, prefixes of them, and disjoint blocks of the pool
    Tm = pr.Tm; shared = a.loss == 'mse'; Hs = None
    if shared: Hs = Tm @ pr.Mz[0] @ Tm.T; assert float((pr.Mz[::997] - pr.Mz[0]).abs().max()) < 1e-9
    mk = lambda nm, x, u, H, lab, raw=False: dict(name=nm, x=x, u=u, H=H, n=len(x), label=lab, raw=raw)
    getH = lambda ds, lo, hi: ds['H'] if ds['H'].dim() == 2 else (Tm @ ds['H'][lo:hi] @ Tm.T if ds['raw'] else ds['H'][lo:hi].double())      # raw: fields in dz coordinates (the cell's own)
    dss = [mk('n%d' % k, pr.x[:k], pr.u[:k], Hs if shared else pr.Mz[:k], 'first %d contexts of the cell' % k, True) for k in (1024, 4096, 16384) if k < n]
    dss.append(mk('cell', pr.x, pr.u, Hs if shared else pr.Mz, 'the cell: %d contexts' % n, True))
    if a.pool and os.path.exists(a.pool):
        pl = torch.load(a.pool, map_location='cpu', weights_only=True); N = len(pl['x']); assert float((pl['A'].to(DEV) @ pl['V'].to(DEV) - pr.a).abs().max()) < 1e-12
        for nm, lo, hi, lab in (('alt', N - a.nalt, N, 'another sample: %d other contexts' % a.nalt), ('pop', N - a.nalt - a.npop, N - a.nalt, 'larger sample: %d other contexts' % a.npop)):
            x = pl['x'][lo:hi].to(DEV); u = pl['u'][lo:hi].to(DEV)
            if shared: H = Hs
            else:
                h = pl['h'][lo:hi].to(DEV); H = torch.empty(hi - lo, d, d, device=DEV, dtype=torch.float32)
                with torch.no_grad():
                    for c0 in range(0, hi - lo, 96):
                        pp = (pr.ln(h[c0:c0 + 96]) @ pr.Um).softmax(-1); mm = pp @ pr.Um.T; Mz = (pr.Um[None] * pp[:, None, :]) @ pr.Um.T - mm[:, :, None] * mm[:, None, :]; H[c0:c0 + 96] = (Tm @ Mz @ Tm.T).float()
                del h
            dss.append(mk(nm, x, u, H, lab)); print(T(), 'data set', nm, hi - lo, 'pool rows', lo, hi, flush=True)
        del pl
    out['datasets'] = {ds['name']: dict(n=ds['n'], label=ds['label']) for ds in dss}; cell = [ds for ds in dss if ds['name'] == 'cell'][0]

    @torch.no_grad()
    def dloss(ds, X, ck=512):
        """X (B, m, D) -> beta x mean loss over the data set, (B,)."""
        tot = torch.zeros(len(X), device=DEV); Wx = X[..., :D0]; Bx = X[..., D0:]
        for lo in range(0, ds['n'], ck):
            x = ds['x'][lo:lo + ck]; u = ds['u'][lo:lo + ck]; phi = gelu(u + sg * torch.einsum('nd,bmd->bnm', x, Wx)); dr = (phi - gelu(u)) @ pr.a + sg * torch.einsum('bnm,bmd->bnd', phi, Bx)
            H = getH(ds, lo, lo + ck); Hd = dr @ H if H.dim() == 2 else torch.einsum('nkl,bnl->bnk', H, dr); tot += .5 * (dr * Hd).sum((1, 2))
        return beta * tot / ds['n']
    with torch.no_grad(): X = torch.cat([W, b], 1)[None]; Ud = float(.5 * X.square().sum() + dloss(cell, X)[0])
    out['check_dloss'] = dict(U_pipeline=Up, U_here=Ud, abs_diff=abs(Up - Ud)); print(T(), 'CHECK data-set loss', json.dumps(out['check_dloss']), flush=True); assert abs(Up - Ud) < 1e-6 * max(1., abs(Up))

    # ---- centre of q(W): the single Gaussian's pieces; Laplace at the trained weights
    cm = at(muW); Lmu, mbmu, hlmu = cm['L'], cm['mb'], cm['hl']; out['centre'] = dict(W_norm=float(mu.norm()), readout_mean_norm=float(mbmu.norm()), S=cm['S'], nlq=nlq(muW), hl=hlmu)

    def Jmul(dl):
        nr = float(wh(dl.reshape(-1)).norm())
        if nr < 1e-12: return torch.zeros(m, d, device=DEV)
        h = a.fd / nr; return (at(muW + h * dl, False)['mb'] - at(muW - h * dl, False)['mb']) / (2 * h)

    def hvp(vs):
        x = torch.zeros(1, m, D, device=DEV, requires_grad=True)
        with torch.enable_grad():
            gr, = torch.autograd.grad(pr.U(x)[0], x, create_graph=True); res = [torch.autograd.grad((gr[0] * v).sum(), x, retain_graph=True)[0][0].detach() for v in vs]
        return res, float(gr.detach().norm())
    _, g0 = hvp([]); out['grad_norm_at_trained_weights'] = g0; print(T(), 'centre', json.dumps(out['centre']), '| |grad U| at the trained weights %.3e' % g0, flush=True)

    # ---- bases: trained weights, chain samples (0-3 started at the trained weights, 4-7 at prior draws), a draw from the Ansatz
    bases = {}; rs = torch.load(f'{a.src}/ref/samples.pt') if os.path.exists(f'{a.src}/ref/samples.pt') else None
    for nm in [x for x in a.bases.split(',') if x]:
        if nm == 'tw': Wb = torch.zeros(m, D0, device=DEV); bb = torch.zeros(m, d, device=DEV); lab = 'the trained weights'
        elif nm[0] == 's':
            if rs is None: continue
            x = rs[int(nm[1:]), -1].double().to(DEV); Wb, bb = x[:, :D0].contiguous(), x[:, D0:].contiguous(); lab = 'posterior sample (chain %s, started at %s)' % (nm[1:], 'the trained weights' if int(nm[1:]) < rs.shape[0] // 2 else 'a prior draw')
        else:
            gen = torch.Generator(device=DEV); gen.manual_seed(7000 + int(nm[1:])); Wb = (mu + torch.randn(Nw, device=DEV, generator=gen) @ Ls.T).view(m, D0); c = at(Wb)
            bb = c['mb'] + torch.linalg.solve_triangular(c['L'].T, torch.randn(Nb, 1, device=DEV, generator=gen), upper=True)[:, 0].view(m, d); lab = 'draw from the Ansatz'; del c
        c = at(Wb); JD = Jmul(Wb - muW); x0 = torch.cat([Wb, bb], 1); (Hx0,), _ = hvp([x0]); u0 = wh(Wb.reshape(-1) - mu)
        xi2 = float((c['L'].T @ (bb - c['mb']).reshape(-1)).square().sum()) / Nb; mis = Lmu.T @ (bb - mbmu - JD).reshape(-1); misc = c['L'].T @ (mbmu + JD - c['mb']).reshape(-1)
        with torch.no_grad(): Ub = float(pr.U(x0[None])[0])
        info = dict(label=lab, U=Ub, S=c['S'], V_sc=c['S'] - nlq(Wb), xi2_over_Nb=xi2, whitened_W_dist2_over_Nw=float(u0.square().sum()) / Nw, lin_xi2_over_Nb=float(mis.square().sum()) / Nb,
                    lin_centre_miss_in_conditional_sd=float(misc.norm()), W_norm2_over_Nw=float(Wb.square().mean()), b_norm2_over_Nb=float(bb.square().mean()), laplace_energy=.5 * float((x0 * Hx0).sum()))
        bases[nm] = dict(W=Wb, b=bb, mb=c['mb'], JD=JD, Hx0=Hx0, u0=u0, info=info, lab=lab); del c, mis, misc; print(T(), 'BASE', nm, json.dumps(info), flush=True)
    out['bases'] = {k: v['info'] for k, v in bases.items()}; save()

    # ---- rescaling screen: all neurons, exact, every data set
    sm = torch.logspace(-6, math.log10(a.smax), a.nlog, device=DEV, dtype=torch.float64); sgrid = torch.cat([-sm.flip(0), torch.zeros(1, device=DEV, dtype=torch.float64), sm]); scr = {}

    @torch.no_grad()
    def screen(ds, Wb, bb, ck=384):
        at_ = a0 + sg * bb; eW = w0 / sg + Wb; eB = at_ / sg; ns = len(sgrid); F1 = torch.zeros(m, ns, device=DEV); F2 = torch.zeros_like(F1); F3 = torch.zeros_like(F1); G1 = torch.zeros(m, device=DEV); G2 = torch.zeros_like(G1); L0 = 0.
        for lo in range(0, ds['n'], ck):
            x = ds['x'][lo:lo + ck]; u = ds['u'][lo:lo + ck]; pre0 = u + sg * x @ Wb.T; ph0 = gelu(pre0); dr0 = (ph0 - gelu(u)) @ a0 + sg * ph0 @ bb
            H = getH(ds, lo, lo + ck)
            if H.dim() == 2: Hd = dr0 @ H; A2 = ((at_ @ H) * at_).sum(1)[None].expand(len(x), m)
            else: Hd = torch.einsum('nkl,nl->nk', H, dr0); A2 = (torch.einsum('nkl,jl->njk', H, at_) * at_[None]).sum(-1)
            L0 += .5 * float((dr0 * Hd).sum()); A1 = Hd @ at_.T; phs = gelu(pre0[:, :, None] * (1 + sgrid)[None, None, :])
            F1 += torch.einsum('nms,nm->ms', phs, A1); F2 += torch.einsum('nms,nm->ms', phs.square(), A2); F3 += torch.einsum('nms,nm->ms', phs, ph0 * A2); G1 += (ph0 * A1).sum(0); G2 += (ph0.square() * A2).sum(0)
        w = beta / ds['n']; c0 = w * (L0 + F1 - G1[:, None] + .5 * (F2 - 2 * F3 + G2[:, None])); c1 = w * (F1 + F2 - F3); c2 = w * F2
        e0 = .5 * float(Wb.square().sum() + bb.square().sum()) + sgrid[None] * (Wb * eW).sum(1)[:, None] + .5 * sgrid.square()[None] * eW.square().sum(1)[:, None] + c0
        return torch.stack([e0, (bb * eB).sum(1)[:, None] + c1, eB.square().sum(1)[:, None] + c2], -1), eW, eB
    if 'screen' in do:
        for bn, B_ in bases.items():
            scr[bn] = {}
            for ds in (dss if bn in a.screen_pop.split(',') else [cell]):
                e, eW, eB = screen(ds, B_['W'], B_['b']); st = slice_stats(sgrid, e)
                if ds['name'] == 'cell':
                    B_['scr'] = (e, st); chk = []
                    for j, si, t in ((3, a.nlog + 40, .3), (100, a.nlog - 60, -.2), (200, a.nlog + 90, .05)):                      # against the pipeline's own energy
                        x = torch.cat([B_['W'], B_['b']], 1).clone(); x[j, :D0] += sgrid[si] * eW[j]; x[j, D0:] += t * eB[j]
                        with torch.no_grad(): chk.append(abs(float(pr.U(x[None])[0]) - float(e[j, si, 0] + e[j, si, 1] * t + .5 * e[j, si, 2] * t * t)) / max(1., abs(float(pr.U(x[None])[0]))))
                    out.setdefault('check_screen', {})[bn] = chk; assert max(chk) < 1e-7, chk
                    out.setdefault('screen_stats', {})[bn] = {k: [round(float(v), 6) for v in st[k]] for k in st}
                    ngs = st['ng']; print(T(), 'SCREEN', bn, 'slice non-Gaussianity over %d neurons: median %.4f, 90%% %.4f, max %.4f (neuron %d) | floor bend (widths) median %.3f max %.3f | relative rescale per slice s.d.: median %.4f | check %.1e'
                                          % (m, float(ngs.median()), float(ngs.quantile(.9)), float(ngs.max()), int(ngs.argmax()), float(st['bend'].median()), float(st['bend'].max()), float(st['sd_s'].median()), max(chk)), flush=True)
                else:
                    out.setdefault('screen_ng', {}).setdefault(bn, {})[ds['name']] = [round(float(v), 6) for v in st['ng']]
                e0min = e[..., 0].min(1, keepdim=True).values; ee = e.clone(); ee[..., 0] -= e0min; scr[bn][ds['name']] = dict(e=ee.float().cpu(), e0min=e0min[:, 0].cpu())
        torch.save(dict(sgrid=sgrid.cpu(), screen=scr, w0_norm=w0.norm(dim=1).cpu(), a0_norm=a0.norm(dim=1).cpu(), args=vars(a)), a.out + '_screen.pt'); save(); print(T(), 'screen saved', flush=True)

    # ---- scores: summed KL for the Ansatz, NNGP and the single Gaussian
    if 'score' in do and rs is not None:
        B, Sn = rs.shape[:2]; per = max(1, a.fwd // B); keep = torch.arange(Sn // 4, Sn); pick = keep[torch.linspace(0, len(keep) - 1, per).round().long()]; Xp = rs[:, pick].reshape(-1, m, D).double().to(DEV)
        vp = dict(sc=[], ref_sc=[], lin=[]); xi2 = []; lx2 = []
        for j in range(len(Xp)):
            W = Xp[j, :, :D0].contiguous(); bb = Xp[j, :, D0:].contiguous(); c = at(W); r = c['L'].T @ (bb - c['mb']).reshape(-1); U = c['S'] - c['hl'] + .5 * float(r.square().sum()); JD = Jmul(W - muW); rl = Lmu.T @ (bb - mbmu - JD).reshape(-1)
            nl = nlq(W); vp['sc'].append(c['S'] - nl); vp['ref_sc'].append(c['S'] - .5 * float(W.square().sum())); vp['lin'].append(U - (nl - hlmu + .5 * float(rl.square().sum()))); xi2.append(float(r.square().sum()) / Nb); lx2.append(float(rl.square().sum()) / Nb); del c
            if j % 4 == 3: print(T(), 'posterior sample %d/%d  V sc %.2f  lin %.2f  |xi|^2/Nb %.4f  lin %.3f' % (j + 1, len(Xp), vp['sc'][-1], vp['lin'][-1], xi2[-1], lx2[-1]), flush=True)
        torch.manual_seed(a.seed + 1); z = torch.randn(a.K, Nw, device=DEV); Xq = mu + z @ Ls.T; vq = dict(sc=[], ref_sc=[], lin=[]); zr = torch.randn(a.K, Nw, device=DEV)
        for j in range(a.K):
            W = Xq[j].view(m, D0); c = at(W); nl = nlq(W); vq['sc'].append(c['S'] - nl); JD = Jmul(W - muW); xi = torch.randn(Nb, device=DEV); bl = mbmu + JD + torch.linalg.solve_triangular(Lmu.T, xi[:, None], upper=True)[:, 0].view(m, d)
            U = c['S'] - c['hl'] + .5 * float((c['L'].T @ (bl - c['mb']).reshape(-1)).square().sum()); vq['lin'].append(U - (nl - hlmu + .5 * float(xi.square().sum()))); del c
            Wr = zr[j].view(m, D0); c = at(Wr, False); vq['ref_sc'].append(c['S'] - .5 * float(Wr.square().sum()))
            if j % 4 == 3: print(T(), 'draw %d/%d  V sc %.2f  lin %.2f  nngp %.2f' % (j + 1, a.K, vq['sc'][-1], vq['lin'][-1], vq['ref_sc'][-1]), flush=True)
        sc = {}
        for k in vq:
            q_ = torch.tensor(vq[k], dtype=torch.float64); p_ = torch.tensor(vp[k], dtype=torch.float64); pc = p_.view(B, per).mean(1); fb = RC.bar(q_, p_, B)
            sc[k] = dict(EqV=float(q_.mean()), EqV_se=float(q_.std() / len(q_) ** .5), EpV=float(p_.mean()), EpV_se=float(pc.std() / B ** .5), J=float(q_.mean() - p_.mean()), J_se=float((q_.var() / len(q_) + pc.var() / B) ** .5), half_var_q=.5 * float(q_.var()),
                         F_bar=fb, KL_q_p=float(q_.mean()) - fb['F'], KL_p_q=fb['F'] - float(p_.mean()), p_chain_means=pc.tolist(), EpV_trained_start=float(pc[:B // 2].mean()), EpV_prior_start=float(pc[B // 2:].mean()), vq=vq[k], vp=vp[k])
            print(T(), 'SCORE', k, json.dumps({x: sc[k][x] for x in ('J', 'J_se', 'KL_q_p', 'KL_p_q', 'EpV_trained_start', 'EpV_prior_start', 'half_var_q')}), flush=True)
        with torch.no_grad(): bl_ = [float(pr.U(Xp[j:j + 1])[0]) - .5 * float(Xp[j].square().sum()) for j in range(len(Xp))]
        out['score'] = dict(q=sc, posterior=dict(samples=len(Xp), chains=B, per_chain=per, xi2_over_Nb=xi2, lin_xi2_over_Nb=lx2, beta_loss=bl_, beta_loss_mean=sum(bl_) / len(bl_), W_norm2_over_Nw=float(Xp[:, :, :D0].square().mean()), b_norm2_over_Nb=float(Xp[:, :, D0:].square().mean())))
        out['score']['complexity_from_F_bar'] = sc['sc']['F_bar']['F'] - out['score']['posterior']['beta_loss_mean']; save()

    # ---- panels
    def panel(kind, bn, dW, db, sg_, **meta):
        B_ = bases[bn]; Wb, bb = B_['W'], B_['b']; rec = {k: [] for k in ('S', 'hl', 'q0', 'q1', 'q2', 'nlq', 'pw')}
        for s in sg_:
            W = Wb + s * dW; c = at(W); r0 = c['L'].T @ (bb - c['mb']).reshape(-1); r1 = c['L'].T @ db.reshape(-1)
            for k, v in (('S', c['S']), ('hl', c['hl']), ('q0', .5 * float(r0 @ r0)), ('q1', float(r0 @ r1)), ('q2', float(r1 @ r1)), ('nlq', nlq(W)), ('pw', .5 * float(W.square().sum()))): rec[k].append(v)
            del c
        with torch.no_grad():
            X = torch.stack([torch.cat([Wb + s * dW, bb + t * db], 1) for s in sg_ for t in (-1., 0., 1.)]); pri = .5 * X.square().sum((1, 2)); dat = {}
            for ds in dss: Ev = (pri + dloss(ds, X)).view(len(sg_), 3); dat[ds['name']] = dict(e0=Ev[:, 1].tolist(), e1=((Ev[:, 2] - Ev[:, 0]) / 2).tolist(), e2=(Ev[:, 2] + Ev[:, 0] - 2 * Ev[:, 1]).tolist())
        chk = max(max(abs(x - (S_ - h_ + q_)) for x, S_, h_, q_ in zip(dat['cell']['e0'], rec['S'], rec['hl'], rec['q0'])), max(abs(x - y) for x, y in zip(dat['cell']['e1'], rec['q1'])))
        JdW = Jmul(dW); r0 = Lmu.T @ (bb - mbmu - B_['JD']).reshape(-1); rs_ = -(Lmu.T @ JdW.reshape(-1)); rt = Lmu.T @ db.reshape(-1)
        lin = dict(hl=hlmu, a00=float(r0 @ r0), a0s=float(r0 @ rs_), a0t=float(r0 @ rt), ass=float(rs_ @ rs_), ast=float(rs_ @ rt), att=float(rt @ rt))
        u1 = wh(dW.reshape(-1)); nq = dict(ld=ld, n00=float(B_['u0'] @ B_['u0']), n0s=float(B_['u0'] @ u1), nss=float(u1 @ u1))
        es = torch.cat([dW, torch.zeros(m, d, device=DEV)], 1); et = torch.cat([torch.zeros(m, D0, device=DEV), db], 1); (Hes, Het), _ = hvp([es, et]); x0 = torch.cat([Wb, bb], 1)
        lap = dict(c00=float((x0 * B_['Hx0']).sum()), c0s=float((es * B_['Hx0']).sum()), c0t=float((et * B_['Hx0']).sum()), css=float((es * Hes).sum()), cst=float((es * Het).sum()), ctt=float((et * Het).sum()))
        p = dict(kind=kind, base=bn, base_label=B_['lab'], s=[float(x) for x in sg_], rec=rec, data=dat, lin=lin, nlq=nq, lap=lap, check_cond_vs_direct=chk, **meta); out['panels'].append(p); save()
        print(T(), 'PANEL', kind, bn, meta.get('tag', ''), 'check %.2e' % chk, 'solves', nsolve[0], flush=True)

    if 'panels' in do:
        unit = lambda v: (v.reshape(-1) / wh(v.reshape(-1)).norm()).view(m, D0); wv, Qe = torch.linalg.eigh(Ls @ Ls.T); print(T(), 'eigh done', flush=True); out['W_var_range'] = [float(wv[0]), float(wv[-1])]; out['W_var_quantiles'] = [float(wv[int(q * (Nw - 1))]) for q in (0., .01, .1, .5, .9, .99, 1.)]
        gen = torch.Generator(device=DEV); gen.manual_seed(1004); vrand = unit(torch.randn(Nw, device=DEV, dtype=torch.float64, generator=gen) @ Ls.T); vstiff = unit(Qe[:, 0].clone()); del Qe; torch.cuda.empty_cache()

        def swindow(Wb, bb, v, db, lim=8., nsc=65, lev=6.):                                                                             # s range holding the exact slice (t integrated out), from direct energies: no solves
            sc_ = torch.linspace(-lim, lim, nsc).tolist()
            with torch.no_grad():
                X = torch.stack([torch.cat([Wb + s * v, bb + t * db], 1) for s in sc_ for t in (-1., 0., 1.)]); Ev = (.5 * X.square().sum((1, 2)) + dloss(cell, X)).view(nsc, 3)
            e0, e1, e2 = Ev[:, 1], (Ev[:, 2] - Ev[:, 0]) / 2, Ev[:, 2] + Ev[:, 0] - 2 * Ev[:, 1]; f = e0 - e1.square() / (2 * e2) + .5 * e2.log(); ok = ((f - f.min()) < lev).nonzero()[:, 0]
            lo, hi = sc_[int(ok.min())], sc_[int(ok.max())]; pad = .15 * (hi - lo) + 2 * lim / (nsc - 1); return torch.linspace(lo - pad, hi + pad, a.ns).tolist()
        for bn in [x for x in a.resc_bases.split(',') if x in bases and 'scr' in bases[x]]:                                           # (a) rescaling planes: worst and median neurons
            e, st = bases[bn]['scr']; order = st['ng'].argsort(descending=True).tolist(); sel = [(j, 'worst %d' % (i + 1)) for i, j in enumerate(order[:a.nworst])] + [(order[m // 2 + i], 'median') for i in range(a.nmed)]
            if bn != 'tw' and a.resc_dir == 'trained' and 'tw' in bases and 'scr' in bases['tw']:                                         # 17 Dec: through a sample, move along the neuron's TRAINED weights (directions that do not depend on the sample), same neurons as at the trained weights
                st_tw = bases['tw']['scr'][1]; order = st_tw['ng'].argsort(descending=True).tolist(); sel = [(j, 'worst %d at the trained weights' % (i + 1)) for i, j in enumerate(order[:a.nworst])] + [(order[m // 2 + i], 'median') for i in range(a.nmed)]
                for j, tag in sel:
                    dW = torch.zeros(m, D0, device=DEV); dW[j] = w0[j] / sg; db = torch.zeros(m, d, device=DEV); db[j] = a0[j] / sg
                    w1 = swindow(bases[bn]['W'], bases[bn]['b'], dW, db, lim=2.); sg_ = swindow(bases[bn]['W'], bases[bn]['b'], dW, db, lim=max(abs(w1[0]), abs(w1[-1])))
                    panel('rescale', bn, dW, db, sg_, tag=tag, neuron=j, ng=None, ng_at_trained=float(st_tw['ng'][j]), bend=None, dir='trained', xlabel='s: neuron %d incoming weights + s x its trained incoming weights' % j, ylabel='t: neuron %d readout weights + t x its trained readout weights' % j)
                continue
            for j, tag in sel:
                dW = torch.zeros(m, D0, device=DEV); dW[j] = w0[j] / sg + bases[bn]['W'][j]; db = torch.zeros(m, d, device=DEV); db[j] = a0[j] / sg + bases[bn]['b'][j]
                lo, hi = float(st['q001'][j]), float(st['q999'][j]); pad = .15 * (hi - lo); sg_ = torch.linspace(lo - pad, hi + pad, a.ns).tolist()
                panel('rescale', bn, dW, db, sg_, tag=tag, neuron=j, ng=float(st['ng'][j]), bend=float(st['bend'][j]), xlabel='incoming weights of neuron %d scaled by (1 + s)' % j, ylabel='readout weights of neuron %d scaled by (1 + t)' % j)
        for bn in [x for x in a.gen_bases.split(',') if x in bases]:                                                                   # (b) generic planes through typical points
            B_ = bases[bn]; Lb = at(B_['W'])['L']
            for wn in [x for x in a.wdirs.split(',') if x]:
                if wn == 'rand': v = vrand; lab = 'random W direction'
                elif wn == 'stiff': v = vstiff; lab = 'most data-constrained W direction (variance %.3f of the prior)' % float(wv[0])
                elif wn in ('cs', 'csmis'):
                    if float(wh((B_['W'] - muW).reshape(-1)).norm()) < 1e-9: continue
                    v = unit(B_['W'] - muW); lab = 'W: from the centre of the fitted Gaussian towards this point'
                else: raise ValueError(wn)
                if wn == 'csmis': dbr = mbmu + B_['JD'] - B_['mb']; rlab = 'readout: from the true conditional centre towards the single Gaussian\'s centre'
                else: dbr = at(B_['W'] + v, False)['mb'] - at(B_['W'] - v, False)['mb']; rlab = 'readout: direction in which the conditional centre moves with this W direction'
                nrm = float((Lb.T @ dbr.reshape(-1)).norm())
                if nrm < 1e-12: continue
                dbn = dbr / nrm
                if wn == a.wdirs.split(',')[-1]: del Lb
                panel('generic', bn, v, dbn, swindow(B_['W'], B_['b'], v, dbn), tag=wn, xlabel=lab + ' (s.d. of the fitted W Gaussian)', ylabel=rlab + ' (conditional s.d.)', response_size=.5 * nrm if wn != 'csmis' else nrm, W_dir_prior_length=float(v.norm()))
    if 'path' in do:                                                                                                                # 17 Dec: W along the line from the centre of q(W) through a typical point; readout along the single Gaussian's miss
        unit = lambda v: (v.reshape(-1) / wh(v.reshape(-1)).norm()).view(m, D0)
        for bn in [x for x in a.path_bases.split(',') if x in bases]:
            B_ = bases[bn]; dv = B_['W'] - muW; R = float(wh(dv.reshape(-1)).norm())
            if R < 1e-9: continue
            v = unit(dv); Lb = at(B_['W'])['L']; dbr = mbmu + B_['JD'] - B_['mb']; nrm = float((Lb.T @ dbr.reshape(-1)).norm()); del Lb; dbn = dbr / nrm
            panel('path', bn, v, dbn, torch.linspace(-R, .3 * R, a.npath).tolist(), tag='centre_to_point', R=R, miss=nrm, xlabel='W: from the centre of the fitted Gaussian (0) through this point (1)', ylabel="readout: from the true conditional centre towards the single Gaussian's centre (conditional s.d. at the point)")
    save(); print('QSLICES_DONE', nsolve[0], 'solves', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--src', required=True); ap.add_argument('--q', required=True); ap.add_argument('--loss', required=True); ap.add_argument('--n', type=int, default=1024); ap.add_argument('--beta', type=float, default=300.)
    ap.add_argument('--gamma', type=float, default=1000.); ap.add_argument('--path_bases', default='s0,s5,q0'); ap.add_argument('--resc_dir', default='trained'); ap.add_argument('--npath', type=int, default=14); ap.add_argument('--pool', default=''); ap.add_argument('--nalt', type=int, default=65536); ap.add_argument('--npop', type=int, default=262144); ap.add_argument('--do', default='screen,score,panels,path')
    ap.add_argument('--bases', default='tw,s0,s5,q0'); ap.add_argument('--screen_pop', default='tw,s0'); ap.add_argument('--resc_bases', default='tw,s0'); ap.add_argument('--gen_bases', default='s0,q0'); ap.add_argument('--wdirs', default='rand,stiff')
    ap.add_argument('--nworst', type=int, default=3); ap.add_argument('--nmed', type=int, default=2); ap.add_argument('--ns', type=int, default=13); ap.add_argument('--slim', type=float, default=3.); ap.add_argument('--nlog', type=int, default=120); ap.add_argument('--smax', type=float, default=3.)
    ap.add_argument('--K', type=int, default=16); ap.add_argument('--fwd', type=int, default=16); ap.add_argument('--fd', type=float, default=.1); ap.add_argument('--chunk', type=int, default=512); ap.add_argument('--seed', type=int, default=21)
    main(ap.parse_args())
