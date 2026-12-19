"""NOTEBOOK 15.91. Optimized full-covariance Gaussian q = N(mu, Lam^-1) on ALL joint coordinates x = (W, b), N = m (D0 + d) = 33,024, plain MSE.
Reverse-KL optimum over all Gaussians:  E_q grad U = 0,  Lam = E_q hess U,  U = |x|^2/2 + beta L  (the pipeline's joint action pr.U). Chain-free fit.
Coordinates here: x = [W.reshape(-1) (m, D0 row-major) ; b.reshape(-1) (m, d row-major)]; the pipeline's state is cat([W, b], 1) per neuron.

Means over q: draws W ~ q_W, readout integrated in closed form over q(b | W) = N(bbar(W), C),  C = Lam_bb^-1,  bbar(W) = mu_b - C Lam_bW (W - mu_W).
U is quadratic in b with Hessian P(W) = I + t sigma^2 (Phi'Phi) (x) Hhat (Hhat the same for every context: plain MSE), so with T0[k,l] = tr(Hhat C_kl):
  E[U_WW | W] = Dense.uww(..., Tr = T0)                 E[U_Wb | W] = Dense.uwb at bbar  (linear in b)          U_bb = P(W)
  E[U_W | W]  = U_W(W, bbar) + t sigma^3 sum_l F[(k,i),l] T0[k,l],  F[(k,i),l] = sum_n phi'_nk x_ni phi_nl       E[U_b | W] = U_b(W, bbar)  (linear in b)
Iteration (as regdense_xc / gvi):  Lam <- (1-eta) Lam + eta mean hess,   mu <- mu - eta Lam^-1 mean grad.
Start: the tables' single Gaussian `lin` as a joint Gaussian: mu = (mu_W, m(mu_W)), Lam_bb = P(mu_W), Lam_Wb = U_Wb(mu), Lam_WW = Lam_W(fit) + U_Wb P^-1 U_bW.
Score: V = U + log q (constants dropped as in q_slices), J = E_q V - E_p V; E_p from the kept samples of the chains in every --src (chains enter the score only).
Usage: q_fullgauss.py --out <dir> --init <W gauss .pt> --src <cell dir with ref/samples.pt> [--src ...] --n --beta --gamma [--iters 20 --hess 8 --K 32 --avg_from 11]
"""
import argparse, json, math, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regcond as RC, regdense_xc as RD
DEV = 'cuda'; T0_ = time.time()


def T(): return '[%6.0fs]' % (time.time() - T0_)


class Full:
    def __init__(self, a):
        self.Dn = RD.Dense(a); Dn = self.Dn; self.pr = Dn.pr; self.a = a; self.m, self.D0, self.d, self.Nw, self.Nb = Dn.m, Dn.D0, Dn.d, Dn.Nw, Dn.Nb; self.N = self.Nw + self.Nb
        self.H0 = .5 * (Dn.Hh[0] + Dn.Hh[0].T)

    def to_x(self, v):
        """(B, N) block order -> pipeline state (B, m, D0 + d)."""
        return torch.cat([v[:, :self.Nw].reshape(-1, self.m, self.D0), v[:, self.Nw:].reshape(-1, self.m, self.d)], 2)

    def U(self, v, bs=8):
        with torch.no_grad():
            return torch.cat([self.pr.U(self.to_x(v[i:i + bs])) for i in range(0, len(v), bs)])

    def grad(self, v):
        """Exact gradient of U at one point v (N,) by autograd, block order."""
        with torch.enable_grad():
            x = self.to_x(v[None]).detach().requires_grad_(True); g, = torch.autograd.grad(self.pr.U(x)[0], x)
        return torch.cat([g[0, :, :self.D0].reshape(-1), g[0, :, self.D0:].reshape(-1)])

    def P(self, phi):
        pr = self.pr; return torch.eye(self.Nb, device=DEV).add_(torch.kron(phi.T @ phi, self.H0), alpha=pr.t * pr.sigma ** 2)

    def tzero(self, C):
        return torch.einsum('kilj,ij->kl', C.view(self.m, self.d, self.m, self.d), self.H0)

    def Fm(self, phi, p1):
        pr = self.pr; F = torch.zeros(self.Nw, self.m, device=DEV)
        for lo in range(0, self.Dn.n, 2048): F.addmm_((p1[lo:lo + 2048, :, None] * pr.x[lo:lo + 2048, None, :]).reshape(-1, self.Nw).T, phi[lo:lo + 2048])
        return F

    def cond_grad(self, W, bbar, Tz):
        """E[grad U | W] over b ~ N(bbar, C), Tz = tzero(C). W (m, D0), bbar (m, d). Returns (N,)."""
        pr = self.pr; phi, p1, _ = self.Dn.derivs(W); g = self.grad(torch.cat([W.reshape(-1), bbar.reshape(-1)]))
        g[:self.Nw] += (pr.t * pr.sigma ** 3) * (self.Fm(phi, p1).view(self.m, self.D0, self.m) * Tz[:, None, :]).sum(-1).reshape(-1); return g

    def cond_hess(self, W, bbar, Tz, out, wt):
        """Adds wt * E[hess U | W] into out (N, N), block order. Tz None: the point Hessian at (W, bbar)."""
        Dn, pr = self.Dn, self.pr; Nw = self.Nw; phi, p1, p2 = Dn.derivs(W); at = pr.a + pr.sigma * bbar; r, s = Dn.rs(phi, at)
        Tr = None if Tz is None else (lambda sl: Tz[None].expand(len(range(*sl.indices(Dn.n))), -1, -1))
        H = Dn.uww(p1, p2, at, s, Tr, phi); out[:Nw, :Nw].add_(H, alpha=wt); del H
        J = Dn.uwb(phi, p1, at, r); out[:Nw, Nw:].add_(J, alpha=wt); out[Nw:, :Nw].add_(J.T, alpha=wt); del J
        P = self.P(phi); out[Nw:, Nw:].add_(P, alpha=wt); del P


def checks(Fu, a):
    """New pieces against autograd and against an exact sigma-point average (rank-3 C; exact because U_W and U_WW are quadratic in b)."""
    Dn, pr = Fu.Dn, Fu.pr; m, D0, d, Nw, Nb, N = Fu.m, Fu.D0, Fu.d, Fu.Nw, Fu.Nb, Fu.N; torch.manual_seed(a.seed); out = {}
    W = .7 * torch.randn(m, D0, device=DEV); b = torch.randn(m, d, device=DEV); v0 = torch.cat([W.reshape(-1), b.reshape(-1)])
    with torch.enable_grad():
        x = Fu.to_x(v0[None]).requires_grad_(True); g, = torch.autograd.grad(pr.U(x)[0], x, create_graph=True)
        tw = torch.randn(m, D0, device=DEV); tb = torch.randn(m, d, device=DEV); hv, = torch.autograd.grad((g[0, :, :D0] * tw).sum() + (g[0, :, D0:] * tb).sum(), x)
    hv = torch.cat([hv[0, :, :D0].reshape(-1), hv[0, :, D0:].reshape(-1)]).detach(); tv = torch.cat([tw.reshape(-1), tb.reshape(-1)]); del g
    with torch.no_grad():
        Hf = torch.zeros(N, N, device=DEV); Fu.cond_hess(W, b, None, Hf, 1.); a1 = Hf @ tv; out['full_hess_vec_rel_err'] = float((a1 - hv).norm() / hv.norm())
        out['full_hess_asym'] = float((Hf - Hf.T).abs().max()); out['bb_block_rel_err'] = float((a1[Nw:] - hv[Nw:]).norm() / hv[Nw:].norm())
        # conditional means with C = sum_r u_r u_r'
        us = [.6 * torch.randn(m, d, device=DEV) for _ in range(3)]; C = sum(torch.outer(u.reshape(-1), u.reshape(-1)) for u in us); Tz = Fu.tzero(C)
        gc = Fu.cond_grad(W, b, Tz); pt = lambda bb: Fu.grad(torch.cat([W.reshape(-1), bb.reshape(-1)])); g0 = pt(b)
        gs = g0 + .5 * sum(pt(b + u) + pt(b - u) - 2 * g0 for u in us); out['cond_grad_rel_err'] = float((gc - gs).norm() / gs.norm()); out['cond_grad_quad_part_norm'] = float((gs - g0).norm())
        Hc = torch.zeros(N, N, device=DEV); Fu.cond_hess(W, b, Tz, Hc, 1.); hc = Hc @ tv; del Hc
        def hvp(bb):
            Hf.zero_(); Fu.cond_hess(W, bb, None, Hf, 1.); return Hf @ tv
        h0 = hvp(b); hs = h0 + .5 * sum(hvp(b + u) + hvp(b - u) - 2 * h0 for u in us); out['cond_hess_vec_rel_err'] = float((hc - hs).norm() / hs.norm()); out['cond_hess_quad_part_norm'] = float((hs - h0).norm())
        del Hf, C
    return out


def kept(src):
    rs = torch.load(f'{src}/ref/samples.pt'); B, Sn = rs.shape[:2]; return rs[:, Sn // 4:].double()          # (chains, kept, m, D0 + d)


def score(Fu, mu, R, Xp, nch, K, seed):
    """R lower, Lam = R R'. V = U - |R'(x - mu)|^2/2 + sum log diag R. Xp (S, N) posterior samples in block order, nch chains of equal length."""
    hl = float(R.diagonal().log().sum()); gen = torch.Generator(device=DEV).manual_seed(seed); z = torch.randn(K // 2, Fu.N, device=DEV, generator=gen); z = torch.cat([z, -z])      # own generator: the fit's random stream is not reset by scoring (it was, in the first run of 19 Dec)
    X = mu + torch.linalg.solve_triangular(R.T, z.T, upper=True).T; vq = Fu.U(X) - .5 * z.square().sum(1) + hl; del X
    zp = (Xp.to(DEV) - mu) @ R; vp = Fu.U(Xp.to(DEV)) - .5 * zp.square().sum(1) + hl; cm = vp.view(nch, -1).mean(1); pair = .5 * (vq[:K // 2] + vq[K // 2:])
    r = dict(EqV=float(vq.mean()), EqV_se=float(pair.std() / len(pair) ** .5), EpV=float(vp.mean()), EpV_se=float(cm.std() / nch ** .5), half_var_q=.5 * float(vq.var()), half_var_p=.5 * float(vp.var()),
             zp2_over_N=float(zp.square().sum(1).mean() / Fu.N), half_logdet_Lam=hl, n_q=K, n_p=len(vp), chains=nch, p_chain_means=cm.tolist())
    r['J'] = r['EqV'] - r['EpV']; r['J_se'] = (r['EqV_se'] ** 2 + r['EpV_se'] ** 2) ** .5; r['F_bar'] = RC.bar(vq, vp, nch); return r


def main(a):
    Fu = Full(a); Dn, pr = Fu.Dn, Fu.pr; m, D0, d, Nw, Nb, N = Fu.m, Fu.D0, Fu.d, Fu.Nw, Fu.Nb, Fu.N; os.makedirs(a.out, exist_ok=True); out = dict(args=vars(a), N=N, Nw=Nw, Nb=Nb, scores={})
    def save(): out['seconds'] = time.time() - T0_; json.dump(out, open(f'{a.out}/result.json', 'w'), indent=1)
    if not a.skip_checks:
        ck = checks(Fu, a); out['checks'] = ck; print(T(), 'CHECK', json.dumps(ck), flush=True); save()
        assert max(ck['full_hess_vec_rel_err'], ck['cond_grad_rel_err'], ck['cond_hess_vec_rel_err']) < 1e-6, 'closed forms disagree'
    # ---- posterior samples (score only)
    Xs = [kept(s) for s in a.src]; nch = sum(x.shape[0] for x in Xs); per = min(x.shape[1] for x in Xs)
    Xp = torch.cat([x[:, -per:] for x in Xs]).reshape(-1, m, D0 + d); Xp = torch.cat([Xp[:, :, :D0].reshape(len(Xp), -1), Xp[:, :, D0:].reshape(len(Xp), -1)], 1); del Xs
    Up = Fu.U(Xp.to(DEV)); out['posterior'] = dict(samples=len(Xp), chains=nch, per_chain=per, U_mean=float(Up.mean()), beta_loss_mean=float((Up - .5 * Xp.to(DEV).square().sum(1)).mean())); print(T(), 'POSTERIOR', json.dumps(out['posterior']), flush=True)
    Fref = None
    if a.fref: Fref = json.load(open(a.fref)); Fref = Fref.get('score', Fref)['q']['sc']['F_bar']; out['F_ansatz'] = Fref

    def report(name, mu, R, seed):
        r = score(Fu, mu, R, Xp, nch, a.Kscore, seed)
        if Fref: r.update(KL_q_p=r['EqV'] - Fref['F'], KL_p_q=Fref['F'] - r['EpV'])
        out['scores'][name] = r; print(T(), 'SCORE', name, json.dumps({k: v for k, v in r.items() if k != 'p_chain_means'}), flush=True); save(); return r

    with torch.no_grad():
        if a.resume:
            ck = torch.load(a.resume, map_location=DEV); mu = ck['mu'].to(DEV); R = ck['R'].to(DEV); Lam = R @ R.T; report('resumed', mu, R, a.seed + 7); del R, ck
        else:                                                         # the `lin` Gaussian as a joint Gaussian
            g = torch.load(a.init, map_location=DEV, weights_only=False); muW = g['mu'].double().reshape(-1); Ls = g['Ls'].double(); LamW = torch.cholesky_inverse(torch.linalg.cholesky(Ls @ Ls.T)); del Ls, g
            c = Dn.cond(muW.view(m, D0)); mb = c['mb'].view(m, d).clone(); Lp = c['L']; phi, p1, p2 = Dn.derivs(muW.view(m, D0)); at = pr.a + pr.sigma * mb; r_, s_ = Dn.rs(phi, at)
            Jm = Dn.uwb(phi, p1, at, r_); Y = torch.linalg.solve_triangular(Lp, Jm.T, upper=False); Lam = torch.empty(N, N, device=DEV); Lam[:Nw, :Nw] = LamW + Y.T @ Y; del Y, LamW
            Lam[:Nw, Nw:] = Jm; Lam[Nw:, :Nw] = Jm.T; Lam[Nw:, Nw:] = c['P']; pk = Fu.P(phi); out['P_kron_vs_cond_rel_err'] = float((pk - c['P']).norm() / pk.norm()); del Jm, c, Lp, pk; mu = torch.cat([muW, mb.reshape(-1)]); Lam = .5 * (Lam + Lam.T)
            out['init'] = dict(grad_b_norm_at_centre=float(Fu.grad(mu)[Nw:].norm()), grad_W_norm_at_centre=float(Fu.grad(mu)[:Nw].norm())); torch.cuda.empty_cache()
            R = torch.linalg.cholesky(Lam); report('start_lin', mu, R, a.seed + 7); del R
        hist = out['history'] = []; Havg = None; muavg = torch.zeros(N, device=DEV); navg = 0; torch.manual_seed(a.seed + 1)
        for k in range(1, a.iters + 1):
            eta = a.eta; R = torch.linalg.cholesky(Lam); hl = float(R.diagonal().log().sum()); h = a.K // 2
            z = torch.randn(h, N, device=DEV); z = torch.stack([z, -z], 1).reshape(a.K, N); X = mu + torch.linalg.solve_triangular(R.T, z.T, upper=True).T
            zg = torch.randn(a.KG // 2, N, device=DEV); zg = torch.cat([zg, -zg]); Vg = Fu.U(mu + torch.linalg.solve_triangular(R.T, zg.T, upper=True).T) - .5 * zg.square().sum(1) + hl; del zg, R
            pairG = .5 * (Vg[:a.KG // 2] + Vg[a.KG // 2:]); G = float(Vg.mean()); torch.cuda.empty_cache()
            C = torch.cholesky_inverse(torch.linalg.cholesky(Lam[Nw:, Nw:])); Tz = Fu.tzero(C); CLbW = C @ Lam[Nw:, :Nw]; trC = float(C.diagonal().sum()); del C
            Hbar = torch.zeros(N, N, device=DEV); gs = []
            for i in range(a.K):
                Wv = X[i, :Nw]; bbar = (mu[Nw:] - CLbW @ (Wv - mu[:Nw])).view(m, d); gs.append(Fu.cond_grad(Wv.view(m, D0), bbar, Tz))
                if i < a.hess: Fu.cond_hess(Wv.view(m, D0), bbar, Tz, Hbar, 1. / a.hess)
            del CLbW, X; gbar = torch.stack(gs).mean(0); g_se = float((torch.stack(gs).view(h, 2, N).mean(1).std(0) / h ** .5).norm()); Hbar = .5 * (Hbar + Hbar.T)
            if a.avg_from and k >= a.avg_from:
                Havg = Hbar.clone() if Havg is None else Havg.add_(Hbar); muavg += mu; navg += 1
            dl = float((Hbar - Lam).norm() / Lam.norm()); dlb = [float((Hbar[s1, s2] - Lam[s1, s2]).norm() / Lam[s1, s2].norm()) for s1, s2 in ((slice(0, Nw), slice(0, Nw)), (slice(0, Nw), slice(Nw, N)), (slice(Nw, N), slice(Nw, N)))]
            nclamp = 0; emin = None; Hbar.sub_(Lam)                                 # Hbar now holds the change; halve the step until the new precision is positive definite
            while True:                                                             # (the GPU eigensolver refuses N = 33,024, so no eigenvalue clamp here; 19 Dec)
                Lam.add_(Hbar, alpha=eta); Rn, info = torch.linalg.cholesky_ex(Lam)
                if int(info) == 0: break
                del Rn; Lam.sub_(Hbar, alpha=eta); eta *= .5; nclamp += 1
                assert eta > 1e-3 * a.eta, 'no positive definite step'
            del Hbar; torch.cuda.empty_cache()
            step = torch.cholesky_solve(gbar[:, None], Rn)[:, 0]; dec = float(gbar @ step)
            if dec > a.clip: step = step * (a.clip / dec) ** .5
            row = dict(k=k, eta_used=eta, G=G, G_se=float(pairG.std() / len(pairG) ** .5), half_var_V=.5 * float(Vg.var()), decrement=dec, grad_norm=float(gbar.norm()), grad_noise_norm=g_se, dLam_rel=dl, dLam_rel_WW_Wb_bb=dlb, n_clamped=nclamp,
                       min_eig_before_clamp=emin, half_logdet_Lam=hl, tr_C=trC, mean_norm=float(mu.norm()), mean_shift_from_start=None, seconds=time.time() - T0_)
            mu = mu - eta * step; hist.append(row); print(T(), 'ITER', json.dumps(row), flush=True); save()
            if k % a.ck_every == 0 or k == a.iters:
                torch.save(dict(mu=mu.cpu(), R=Rn.cpu(), iters=k, args=vars(a)), f'{a.out}/full_ck.tmp'); os.replace(f'{a.out}/full_ck.tmp', f'{a.out}/full_ck.pt')
            if a.score_every and k % a.score_every == 0 and k < a.iters: report(f'iter{k}', mu, Rn, a.seed + 7)
            del Rn
        R = torch.linalg.cholesky(Lam); report('last', mu, R, a.seed + 7); del R, Lam; torch.cuda.empty_cache()
        if navg:
            La = Havg / navg; del Havg; Ra, info = torch.linalg.cholesky_ex(La); ncl = 0; emin = None
            if int(info) != 0: out['avg'] = dict(averaged_iterations=navg, failed='averaged precision is not positive definite; not scored'); save(); print('QFULL_DONE', flush=True); return
            out['avg'] = dict(averaged_iterations=navg, hessian_samples=navg * a.hess, n_clamped=ncl, min_eig_before_clamp=emin); ma = muavg / navg
            torch.save(dict(mu=ma.cpu(), R=Ra.cpu(), iters=a.iters, averaged_iterations=navg, args=vars(a)), f'{a.out}/full_avg.pt'); report('avg', ma, Ra, a.seed + 7)
    save(); print('QFULL_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--init', default=''); ap.add_argument('--resume', default=''); ap.add_argument('--src', action='append', default=[]); ap.add_argument('--fref', default='')
    ap.add_argument('--n', type=int, default=65498); ap.add_argument('--beta', type=float, default=30000.); ap.add_argument('--gamma', type=float, default=10000.)
    ap.add_argument('--iters', type=int, default=20); ap.add_argument('--K', type=int, default=32); ap.add_argument('--hess', type=int, default=8); ap.add_argument('--KG', type=int, default=128); ap.add_argument('--Kscore', type=int, default=1024)
    ap.add_argument('--eta', type=float, default=.35); ap.add_argument('--efloor', type=float, default=.05); ap.add_argument('--clip', type=float, default=400.); ap.add_argument('--avg_from', type=int, default=11)
    ap.add_argument('--score_every', type=int, default=5); ap.add_argument('--ck_every', type=int, default=5); ap.add_argument('--skip_checks', type=int, default=0)
    ap.add_argument('--chunk', type=int, default=512); ap.add_argument('--nc', type=int, default=256); ap.add_argument('--seed', type=int, default=91)
    main(ap.parse_args())
