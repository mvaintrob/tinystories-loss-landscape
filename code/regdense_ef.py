"""[regdense.py + a checkpoint after every iteration (gauss_ck.pt); otherwise identical. 17 Dec 2026]
Dense Gaussian q(W) = N(mu, Lambda^-1) fitted by reverse KL to the readout-integrated target S(W) of regcond.py (joint twin).
Chain-free. Stationarity:  E_q grad S = 0,  Lambda = E_q hess S,  both from closed forms (no autograd, no chains):

  U(W, b) = |W|^2/2 + |b|^2/2 + t sum_n L_n(v_n),  v_n = sum_k phi_nk at_k - e0_n,  at_k = a_k + sigma b_k,  r_n = ghat_n + Hhat_n v_n,  s_nk = at_k . r_n
  U_W[k]            = w_k + t sigma sum_n phi'_nk s_nk x_n
  U_WW[(k,i),(l,j)] = delta + t sigma^2 sum_n x_ni x_nj [ phi'_nk phi'_nl (at_k^T Hhat_n at_l) + delta_kl phi''_nk s_nk ]
  U_Wb[(k,i),(l,j)] = t sigma^2 sum_n phi'_nk x_ni [ delta_kl r_nj + phi_nl (Hhat_n at_k)_j ]
  grad S = E_{b|W} U_W,     hess S = E_{b|W} U_WW - Cov_{b|W}(U_W)                    (exact identities for a marginal)
with b | W ~ N(mb, P^-1) exact. U_W and U_WW are quadratic in b, so their conditional means are closed forms in mb and P^-1;
Cov(U_W) = U_Wb P^-1 U_bW (linear part, exact) + covariance of the quadratic part (sampled with --nq antithetic readout draws and kept
only inside per-neuron blocks: its exact form costs n^2 m^2 d^2, and 99% of its squared norm is inside the blocks).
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

    def hess_S(self, W, c, stats=None):
        pr = self.pr; m, d = self.m, self.d; phi, p1, p2 = self.derivs(W); ab = pr.a + pr.sigma * c['mb'].view(m, d); r, s = self.rs(phi, ab)
        Pinv = torch.cholesky_inverse(c['L']); CbT = Pinv.view(m, d, m, d).permute(1, 3, 0, 2).reshape(d * d, m * m); del Pinv
        Tr = lambda sl: (self.Hh[sl].reshape(-1, d * d) @ CbT).view(-1, m, m)
        H = self.uww(p1, p2, ab, s, Tr, phi); del CbT
        J = self.uwb(phi, p1, ab, r); Y = torch.linalg.solve_triangular(c['L'], J.T, upper=False); del J; JPJ = Y.T @ Y; del Y
        xi = torch.randn(self.Nb, self.a.nq, device=DEV); db = torch.linalg.solve_triangular(c['L'].T, xi, upper=True).T.reshape(-1, m, d); mb = c['mb'].view(1, m, d)
        g0 = self.grad(W, phi, p1, mb)[0]; qv = .5 * (self.grad(W, phi, p1, mb + db) + self.grad(W, phi, p1, mb - db)) - g0; qm = qv.mean(0); qc = qv - qm
        if stats is not None:
            stats.update(tr_EUWW_data=float(H.diagonal().sum()) - self.Nw, tr_linear_cov=float(JPJ.diagonal().sum()), tr_quad_cov=float(qc.square().sum() / (len(qc) - 1)),
                         fro_EUWW_data=float((H - torch.eye(self.Nw, device=DEV)).norm()), fro_linear_cov=float(JPJ.norm()), fro_quad_cov=float((qc @ qc.T).norm() / (len(qc) - 1)), quad_mean_norm=float(qm.norm()))
        H -= JPJ; del JPJ; qk = qc.view(len(qc), m, self.D0)                           # quadratic-part covariance: per-neuron blocks only (cross-neuron share of its
        Hv = H.view(m, self.D0, m, self.D0); ar = torch.arange(m)                       # squared norm is 1% at the block fit, quadcov_diag.py)
        Hv[ar, :, ar, :] -= torch.einsum('ski,skj->kij', qk, qk) / (len(qc) - 1); return H, g0 + qm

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
    best = float('inf')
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
            gbar = torch.stack(gs).mean(0); Hbar = .5 * (Hbar + Hbar.T); dl = float((Hbar - Lam).norm() / Lam.norm()); Lam_new = (1 - eta) * Lam + eta * Hbar; ridge = 0.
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
    print('REGDENSE_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--init', required=True); ap.add_argument('--n', type=int, default=1024); ap.add_argument('--beta', type=float, default=300.)
    ap.add_argument('--gamma', type=float, default=1000.); ap.add_argument('--iters', type=int, default=12); ap.add_argument('--K', type=int, default=32); ap.add_argument('--hess', type=int, default=4)
    ap.add_argument('--nb', type=int, default=8); ap.add_argument('--nq', type=int, default=512); ap.add_argument('--eta', type=float, default=.5); ap.add_argument('--decay', type=float, default=0.)
    ap.add_argument('--efloor', type=float, default=.25); ap.add_argument('--always_clamp', type=int, default=0); ap.add_argument('--clip', type=float, default=50.); ap.add_argument('--floor', type=float, default=.05); ap.add_argument('--chunk', type=int, default=512); ap.add_argument('--nc', type=int, default=256)
    ap.add_argument('--seed', type=int, default=51)
    main(ap.parse_args())
