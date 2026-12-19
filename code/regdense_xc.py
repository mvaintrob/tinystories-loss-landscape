"""[regdense_avg.py + (18 Dec 2026, neuron-direction thread, notebook Entry 25/26) the covariance of the quadratic readout part of U_W is exact and includes the
cross-neuron blocks (Dense.quad_exact). regdense_avg.py sampled it and kept only per-neuron blocks, which is wrong by 10-15 in curvature along some multi-neuron
directions in the wide cold cell (negative averaged curvature, 345 clamped directions). Requires a context-independent output curvature (plain MSE fields). --nq is unused.]
[regdense_ef.py + (18 Dec 2026, neuron-direction thread) --avg_from k0: the mean Hessian samples of iterations >= k0 are averaged (on the CPU) and the
Gaussian with that averaged precision (eigenvalues clamped at --efloor) and the averaged mean is written to gauss_avg.pt: more Hessian samples than the
exponential average of the iteration keeps (about (2 - eta)/eta iterations). Per-neuron diagonal blocks of every iteration's mean Hessian go to hblocks.pt.]
[regdense.py + a checkpoint after every iteration (gauss_ck.pt); otherwise identical. 17 Dec 2026]
Dense Gaussian q(W) = N(mu, Lambda^-1) fitted by reverse KL to the readout-integrated target S(W) of regcond.py (joint twin).
Chain-free. Stationarity:  E_q grad S = 0,  Lambda = E_q hess S,  both from closed forms (no autograd, no chains):

  U(W, b) = |W|^2/2 + |b|^2/2 + t sum_n L_n(v_n),  v_n = sum_k phi_nk at_k - e0_n,  at_k = a_k + sigma b_k,  r_n = ghat_n + Hhat_n v_n,  s_nk = at_k . r_n
  U_W[k]            = w_k + t sigma sum_n phi'_nk s_nk x_n
  U_WW[(k,i),(l,j)] = delta + t sigma^2 sum_n x_ni x_nj [ phi'_nk phi'_nl (at_k^T Hhat_n at_l) + delta_kl phi''_nk s_nk ]
  U_Wb[(k,i),(l,j)] = t sigma^2 sum_n phi'_nk x_ni [ delta_kl r_nj + phi_nl (Hhat_n at_k)_j ]
  grad S = E_{b|W} U_W,     hess S = E_{b|W} U_WW - Cov_{b|W}(U_W)                    (exact identities for a marginal)
with b | W ~ N(mb, P^-1) exact. U_W and U_WW are quadratic in b, so their conditional means are closed forms in mb and P^-1;
Cov(U_W) = U_Wb P^-1 U_bW (linear part, exact) + covariance of the quadratic part (exact, all neuron pairs: Dense.quad_exact; plain MSE only).
Iteration (as gvi.py): Lambda <- (1-eta) Lambda + eta mean hess S,  mu <- mu - eta Lambda^-1 mean grad S.
Usage: regdense.py --out <dir> --init <block gauss .pt> --n --beta --gamma [--iters 12 --K 32 --hess 4]
"""
import shutil, argparse, json, os, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regcond as RC
DEV = 'cuda'


class Dense:
    def __init__(self, a):
        self.pr, self.cond, self.const = RC.setup(a); pr = self.pr; self.a = a
        self.n, self.m, self.D0, self.d = pr.n, pr.m, pr.D0, pr.d; self.Nw, self.Nb = pr.m * pr.D0, pr.m * pr.d
        self.Hh = torch.cat([pr.Tm @ pr.Mz[lo:lo + 4096] @ pr.Tm.T for lo in range(0, pr.n, 4096)]); self.e0 = pr.phi0 @ pr.a
        assert float((self.Hh - self.Hh[0]).abs().max()) <= 1e-12 * float(self.Hh[0].abs().max()), 'quad_exact needs the same output curvature for every context (plain MSE)'
        self.h_eig = torch.linalg.eigvalsh(.5 * (self.Hh[0] + self.Hh[0].T)); self.h_max = float(self.h_eig.abs().max())

    def derivs(self, W):
        with torch.enable_grad():
            pre = (self.pr.u + self.pr.sigma * self.pr.x @ W.detach().T).requires_grad_(True); phi = F.gelu(pre, approximate='tanh')
            p1, = torch.autograd.grad(phi.sum(), pre, create_graph=True); p2, = torch.autograd.grad(p1.sum(), pre)
        return phi.detach(), p1.detach(), p2.detach()

    def rs(self, phi, at):
        """at (m,d) -> r (n,d), s (n,m)."""
        v = phi @ at - self.e0; r = self.pr.ghat + torch.einsum('nij,nj->ni', self.Hh, v); return r, r @ at.T

    def grad(self, W, phi, p1, B):
        """U_W at readouts B (k,m,d) -> (k, Nw)."""
        pr = self.pr; out = []
        for b in B:
            _, s = self.rs(phi, pr.a + pr.sigma * b); out.append((W + pr.t * pr.sigma * (p1 * s).T @ pr.x).reshape(-1))
        return torch.stack(out)

    def uww(self, p1, p2, at, s, Tr=None, phi=None):
        """U_WW at readout at (Tr None), or its conditional mean (Tr = trace tensor chunks provider)."""
        pr = self.pr; n, m, D0 = self.n, self.m, self.D0; H = torch.zeros(m * m, D0 * D0, device=DEV); nc = self.a.nc
        for lo in range(0, n, nc):
            sl = slice(lo, lo + nc); Q = torch.einsum('ki,nil->nkl', at, torch.einsum('nij,lj->nil', self.Hh[sl], at)); ss = s[sl]
            if Tr is not None:
                T = Tr(sl); Q = Q + pr.sigma ** 2 * T; ss = ss + pr.sigma ** 2 * torch.einsum('nl,nkl->nk', phi[sl], T)
            C = p1[sl][:, :, None] * p1[sl][:, None, :] * Q; C.diagonal(dim1=1, dim2=2).add_(p2[sl] * ss)
            xx = (pr.x[sl][:, :, None] * pr.x[sl][:, None, :]).reshape(-1, D0 * D0); H.addmm_(C.reshape(-1, m * m).T, xx)
        H = H.view(m, m, D0, D0).permute(0, 2, 1, 3).reshape(self.Nw, self.Nw).mul_(pr.t * pr.sigma ** 2); H.diagonal().add_(1.); return H

    def uwb(self, phi, p1, at, r):
        pr = self.pr; n, m, D0, d = self.n, self.m, self.D0, self.d; J = torch.zeros(m, D0, m * d, device=DEV); kc, nc = 16, 1024
        for k0 in range(0, m, kc):
            ks = slice(k0, k0 + kc)
            for lo in range(0, n, nc):
                sl = slice(lo, lo + nc); q = torch.einsum('nij,kj->kni', self.Hh[sl], at[ks])                        # kc,nc,d
                E = (p1[sl][:, ks, None] * pr.x[sl][:, None, :]).permute(1, 2, 0)                                    # kc,D0,nc
                J[ks] += torch.bmm(E, (phi[sl][None, :, :, None] * q[:, :, None, :]).reshape(q.shape[0], q.shape[1], m * d))
        J = J.view(m, D0, m, d); J[torch.arange(m), :, torch.arange(m), :] += torch.einsum('nk,ni,nj->kij', p1, pr.x, r)
        return J.reshape(self.Nw, self.Nb).mul_(pr.t * pr.sigma ** 2)

    def quad_exact(self, phi, p1, H=None):
        """Exact mean and covariance over b | W of the part of U_W that is quadratic in b, for a context-independent output curvature Hhat (plain MSE).
        q[(k,i)] = t sigma^3 sum_l F[(k,i),l] db_k' Hhat db_l,  F[(k,i),l] = sum_n phi'_nk x_ni phi_nl.  P = I + t sigma^2 (Phi'Phi) (x) Hhat, so with Hhat = sum_b h_b f_b f_b':
        Cov(db_k, db_l) = sum_b G^b_kl f_b f_b',  G^b = (I + t sigma^2 h_b Phi'Phi)^-1,  and by Isserlis
          E q[(k,i)]              = t sigma^3 sum_b h_b (F G^b)[(k,i),k]
          Cov(q[(k,i)], q[(l,j)]) = (t sigma^3)^2 sum_b h_b^2 { G^b_kl (F G^b F')[(k,i),(l,j)] + (F G^b)[(k,i),l] (F G^b)[(l,j),k] }
        Returns the mean; if H is given the covariance is subtracted from it in place and its trace returned."""
        pr = self.pr; n, m, D0 = self.n, self.m, self.D0; Fm = torch.zeros(self.Nw, m, device=DEV)
        for lo in range(0, n, 2048): Fm.addmm_((p1[lo:lo + 2048, :, None] * pr.x[lo:lo + 2048, None, :]).reshape(-1, self.Nw).T, phi[lo:lo + 2048])
        Kp = phi.T @ phi; cq = pr.t * pr.sigma ** 3; qm = torch.zeros(m, D0, device=DEV); eye = torch.eye(m, device=DEV); tr = 0.
        for hb in self.h_eig.tolist():
            if abs(hb) < 1e-12 * self.h_max: continue
            G = torch.linalg.inv(eye + pr.t * pr.sigma ** 2 * hb * Kp); G = .5 * (G + G.T); Y = Fm @ G; Yv = Y.view(m, D0, m); qm += (cq * hb) * torch.einsum('kik->ki', Yv)
            if H is not None:
                T = (Y @ Fm.T).view(m, D0, m, D0); T *= G[:, None, :, None]; T += Yv[:, :, :, None] * Yv.permute(2, 0, 1)[:, None, :, :]; T = T.view(self.Nw, self.Nw); tr += (cq * hb) ** 2 * float(T.diagonal().sum()); H.sub_(T, alpha=(cq * hb) ** 2); del T
        return qm.reshape(-1), tr

    def hess_S(self, W, c, stats=None):
        pr = self.pr; m, d = self.m, self.d; phi, p1, p2 = self.derivs(W); ab = pr.a + pr.sigma * c['mb'].view(m, d); r, s = self.rs(phi, ab)
        Pinv = torch.cholesky_inverse(c['L']); CbT = Pinv.view(m, d, m, d).permute(1, 3, 0, 2).reshape(d * d, m * m); del Pinv
        Tr = lambda sl: (self.Hh[sl].reshape(-1, d * d) @ CbT).view(-1, m, m)
        H = self.uww(p1, p2, ab, s, Tr, phi); del CbT
        J = self.uwb(phi, p1, ab, r); Y = torch.linalg.solve_triangular(c['L'], J.T, upper=False); del J; JPJ = Y.T @ Y; del Y
        if stats is not None: stats.update(tr_EUWW_data=float(H.diagonal().sum()) - self.Nw, tr_linear_cov=float(JPJ.diagonal().sum()), fro_EUWW_data=float((H - torch.eye(self.Nw, device=DEV)).norm()), fro_linear_cov=float(JPJ.norm()))
        H -= JPJ; del JPJ; g0 = self.grad(W, phi, p1, c['mb'].view(1, m, d))[0]; qm, trq = self.quad_exact(phi, p1, H)       # 18 Dec 2026: quadratic-part covariance in full and exact (was: sampled, per-neuron blocks only)
        if stats is not None: stats.update(tr_quad_cov=trq, quad_mean_norm=float(qm.norm()))
        return H, g0 + qm

    def grad_S(self, W, c, nb):
        """Sampled conditional mean of U_W (antithetic readout pairs: exact up to the noise of the quadratic part)."""
        m, d = self.m, self.d; phi, p1, _ = self.derivs(W); mb = c['mb'].view(1, m, d)
        db = torch.linalg.solve_triangular(c['L'].T, torch.randn(self.Nb, nb, device=DEV), upper=True).T.reshape(-1, m, d)
        return .5 * (self.grad(W, phi, p1, mb + db) + self.grad(W, phi, p1, mb - db)).mean(0)


def checks(Dn, a):
    """Closed forms against autograd on the pipeline's own joint action, and grad/hess S against finite differences of S."""
    pr = Dn.pr; m, D0, d = Dn.m, Dn.D0, Dn.d; torch.manual_seed(a.seed); W = .7 * torch.randn(m, D0, device=DEV); b = torch.randn(m, d, device=DEV)
    x = torch.cat([W, b], 1)[None].requires_grad_(True); g, = torch.autograd.grad(pr.U(x)[0], x, create_graph=True); phi, p1, p2 = Dn.derivs(W); at = pr.a + pr.sigma * b
    r, s = Dn.rs(phi, at); gc = Dn.grad(W, phi, p1, b[None])[0]; out = dict(grad_rel_err=float((gc - g[0, :, :D0].reshape(-1)).norm() / gc.norm()))
    v = torch.randn(m, D0, device=DEV); vb = torch.randn(m, d, device=DEV)
    hv, = torch.autograd.grad((g[0, :, :D0] * v).sum(), x, retain_graph=True); H = Dn.uww(p1, p2, at, s); J = Dn.uwb(phi, p1, at, r)
    a1 = H @ v.reshape(-1); out['uww_rel_err'] = float((a1 - hv[0, :, :D0].reshape(-1)).norm() / a1.norm())
    a2 = J.T @ v.reshape(-1); out['uwb_rel_err'] = float((a2 - hv[0, :, D0:].reshape(-1)).norm() / a2.norm()); del H, J, g, hv
    with torch.no_grad():
        c = Dn.cond(W); st = {}; Hs, gS = Dn.hess_S(W, c, st); eps = 1e-4; v = v / v.norm()
        Sp, Sm = Dn.cond(W + eps * v)['S'], Dn.cond(W - eps * v)['S']; out['gradS_fd'] = (Sp - Sm) / (2 * eps); out['gradS_closed'] = float((gS * v.reshape(-1)).sum())
        out['hessS_fd_vHv'] = (Sp - 2 * c['S'] + Sm) / eps ** 2; out['hessS_closed_vHv'] = float(v.reshape(-1) @ (Hs @ v.reshape(-1))); out['pieces_at_test_point'] = st
    return out


def main(a):
    Dn = Dense(a); pr = Dn.pr; m, D0, Nw = Dn.m, Dn.D0, Dn.Nw; os.makedirs(a.out, exist_ok=True); t0 = time.time()
    ck = checks(Dn, a); print('CHECK', json.dumps(ck), flush=True); json.dump(ck, open(f'{a.out}/checks.json', 'w'), indent=1)
    assert max(ck['grad_rel_err'], ck['uww_rel_err'], ck['uwb_rel_err']) < 1e-6, 'closed-form derivatives disagree with autograd'
    g = torch.load(a.init, map_location=DEV, weights_only=False); mu = g['mu'].double().reshape(-1); Ls = g['Ls'].double()
    Lam = torch.cholesky_inverse(torch.linalg.cholesky(Ls @ Ls.T)); Lam = .5 * (Lam + Lam.T); del Ls, g; hist = []; torch.manual_seed(a.seed + 1)
    best = float('inf'); Havg = None; muavg = torch.zeros(Nw, dtype=torch.float64); navg = 0; hblocks = []; ar_m = torch.arange(m, device=DEV)
    with torch.no_grad():
        for k in range(1, a.iters + 1):
            eta = a.eta / (1 + k / a.decay) if a.decay else a.eta; R = torch.linalg.cholesky(Lam); h = a.K // 2
            z = torch.randn(h, Nw, device=DEV); z = torch.stack([z, -z], 1).reshape(a.K, Nw)                       # antithetic neighbours
            X = mu + torch.linalg.solve_triangular(R.T, z.T, upper=True).T; gs = []; S = []; Hbar = torch.zeros(Nw, Nw, device=DEV); st = {}
            for i in range(a.K):
                W = X[i].view(m, D0); c = Dn.cond(W); S.append(c['S'])
                if i < a.hess:
                    H, gi = Dn.hess_S(W, c, st if i == 0 else None); Hbar += H / a.hess; del H
                else:
                    gi = Dn.grad_S(W, c, a.nb)
                gs.append(gi); del c
            S = torch.tensor(S, device=DEV); Vq = S - .5 * z.square().sum(1); hl = float(R.diagonal().log().sum()); G = float(Vq.mean()) + hl
            gbar = torch.stack(gs).mean(0); Hbar = .5 * (Hbar + Hbar.T); hblocks.append(Hbar.view(m, D0, m, D0)[ar_m, :, ar_m, :].float().cpu()); torch.save(torch.stack(hblocks), f'{a.out}/hblocks.pt')
            if a.avg_from and k >= a.avg_from:
                Havg = Hbar.cpu().clone() if Havg is None else Havg.add_(Hbar.cpu()); muavg += mu.cpu(); navg += 1; torch.save(dict(Havg=Havg, muavg=muavg, navg=navg), f'{a.out}/havg.tmp'); os.replace(f'{a.out}/havg.tmp', f'{a.out}/havg.pt')
            dl = float((Hbar - Lam).norm() / Lam.norm()); Lam_new = (1 - eta) * Lam + eta * Hbar; ridge = 0.
            Rn, info = torch.linalg.cholesky_ex(Lam_new); nclamp = 0; emin = None
            if int(info) != 0 or a.always_clamp:                                  # 17 Dec: clamp the eigenvalues of the new precision at --efloor instead of adding a uniform ridge (which collapsed q in the wide cells)
                del Rn; torch.cuda.empty_cache(); ev, Q = torch.linalg.eigh(Lam_new); emin = float(ev.min()); nclamp = int((ev < a.efloor).sum()); Lam_new = (Q * ev.clamp(min=a.efloor)) @ Q.T; del Q, ev; Lam_new = .5 * (Lam_new + Lam_new.T)
                torch.cuda.empty_cache(); Rn = torch.linalg.cholesky(Lam_new); ridge = -1.
            step = torch.cholesky_solve(gbar[:, None], Rn)[:, 0]; del Rn; dec = float(gbar @ step)
            if dec > a.clip: step = step * (a.clip / dec) ** .5
            row = dict(k=k, eta=eta, G=G, G_se=float(Vq.view(h, 2).mean(1).std() / h ** .5), half_var_V=.5 * float(Vq.var()), decrement=dec, dLam_rel=dl, ridge=ridge, n_clamped=nclamp, min_eig_before_clamp=emin,
                       half_logdet_Lam=hl, mean_norm=float(mu.norm()), pieces=st, seconds=time.time() - t0)
            hist.append(row); print(json.dumps(row), flush=True); Lam = Lam_new; mu = mu - eta * step; del Hbar; json.dump(hist, open(f'{a.out}/history.json', 'w'))
            if G < best and os.path.exists(f'{a.out}/gauss_ck.pt' if k > 1 else a.init): best = G; shutil.copyfile(f'{a.out}/gauss_ck.pt' if k > 1 else a.init, f'{a.out}/gauss_best.pt'); json.dump(dict(G=G, G_se=row['G_se'], state_after_iteration=k - 1), open(f'{a.out}/best.json', 'w'))   # G_k scores the state BEFORE update k
            Rk = torch.linalg.cholesky(Lam); Lk = torch.linalg.solve_triangular(Rk.T, torch.eye(Nw, device=DEV), upper=True)          # checkpoint every iteration (17 Dec)
            torch.save(dict(mu=mu.cpu(), Ls=Lk.cpu(), logdet=-float(Rk.diagonal().log().sum()), args=vars(a), iters=k), f'{a.out}/gauss_ck.tmp'); os.replace(f'{a.out}/gauss_ck.tmp', f'{a.out}/gauss_ck.pt'); del Rk, Lk
        R = torch.linalg.cholesky(Lam); Ls = torch.linalg.solve_triangular(R.T, torch.eye(Nw, device=DEV), upper=True)
        torch.save(dict(mu=mu.cpu(), Ls=Ls.cpu(), logdet=-float(R.diagonal().log().sum()), args=vars(a), iters=a.iters), f'{a.out}/gauss_gvi.pt')
        if navg:
            del Lam, R, Ls; torch.cuda.empty_cache(); La = (Havg / navg).to(DEV); del Havg; ev, Q = torch.linalg.eigh(La); del La; ncl = int((ev < a.efloor).sum()); emin = float(ev.min()); La = (Q * ev.clamp(min=a.efloor)) @ Q.T; del Q, ev; La = .5 * (La + La.T); torch.cuda.empty_cache()
            Ra = torch.linalg.cholesky(La); La_s = torch.linalg.solve_triangular(Ra.T, torch.eye(Nw, device=DEV), upper=True)
            torch.save(dict(mu=muavg / navg, Ls=La_s.cpu(), logdet=-float(Ra.diagonal().log().sum()), args=vars(a), iters=a.iters, averaged_iterations=navg, n_clamped=ncl, min_eig_before_clamp=emin), f'{a.out}/gauss_avg.pt')
            print('AVG', json.dumps(dict(averaged_iterations=navg, hessian_samples=navg * a.hess, n_clamped=ncl, min_eig_before_clamp=emin)), flush=True)
    print('REGDENSE_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--init', required=True); ap.add_argument('--n', type=int, default=1024); ap.add_argument('--beta', type=float, default=300.)
    ap.add_argument('--gamma', type=float, default=1000.); ap.add_argument('--iters', type=int, default=12); ap.add_argument('--K', type=int, default=32); ap.add_argument('--hess', type=int, default=4)
    ap.add_argument('--nb', type=int, default=8); ap.add_argument('--nq', type=int, default=512); ap.add_argument('--eta', type=float, default=.5); ap.add_argument('--decay', type=float, default=0.)
    ap.add_argument('--efloor', type=float, default=.25); ap.add_argument('--always_clamp', type=int, default=0); ap.add_argument('--clip', type=float, default=50.); ap.add_argument('--floor', type=float, default=.05); ap.add_argument('--chunk', type=int, default=512); ap.add_argument('--nc', type=int, default=256)
    ap.add_argument('--seed', type=int, default=51); ap.add_argument('--avg_from', type=int, default=0)
    main(ap.parse_args())
