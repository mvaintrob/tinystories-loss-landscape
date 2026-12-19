"""Dense Gaussian q(W) fitted to the TRUE-CE joint target with the readout handled by the CE-native conditional of cecond.py.
Chain-free; starts from a W Gaussian fitted to the quadratic twin (--init) and never sees CE chains.

Target for q(W): the CE W-marginal, through the marginal identities with the readout conditional replaced by its Laplace Gaussian
N(m(W), H(W)^-1) (the only approximation in the fit; the score in cecond.py is exact for whatever q(W) comes out):
    grad S = E_b U_W,        hess S = E_b U_WW - Cov_b(U_W).
At (W, b), with g_n, M_n the exact CE gradient / Hessian in the rotated block output and at = a + sigma b:
    U_W[k]            = w_k + t sigma sum_n phi'_nk (at_k . g_n) x_n
    U_WW[(k,i),(l,j)] = delta + t sigma^2 sum_n x_ni x_nj [phi'_nk phi'_nl at_k^T M_n at_l + delta_kl phi''_nk at_k . g_n]
    U_Wb[(k,i),(l,j)] = t sigma^2 sum_n phi'_nk x_ni [delta_kl g_nj + phi_nl (M_n at_k)_j]
E_b U_WW: mean over --nh antithetic readout pairs. Cov_b(U_W): U_Wb H^-1 U_bW at the mode (exact for the linear part) plus, inside
per-neuron blocks only, the sampled covariance of the rest (block covariance of U_W samples minus that of their linear part).
Usage: cedense.py --out <dir> --init <W gauss .pt> --n --beta --gamma [--iters 10 --K 24 --hess 4]
"""
import argparse, json, os, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cecond as CC
DEV = 'cuda'


class Fit(CC.CE):
    def derivs(self, W):
        with torch.enable_grad():
            pre = (self.pr.u + self.pr.sigma * self.pr.x @ W.detach().T).requires_grad_(True); phi = F.gelu(pre, approximate='tanh')
            p1, = torch.autograd.grad(phi.sum(), pre, create_graph=True); p2, = torch.autograd.grad(p1.sum(), pre)
        return phi.detach(), p1.detach(), p2.detach()

    def grad(self, W, phi, p1, B):
        pr = self.pr; out = []
        for b in B:
            at = pr.a + pr.sigma * b; _, g, _ = self.point(phi @ at - self.e0); out.append((W + pr.t * pr.sigma * (p1 * (g @ at.T)).T @ pr.x).reshape(-1))
        return torch.stack(out)

    def uww(self, p1, p2, at, g, M):
        pr = self.pr; n, m, D0 = self.n, self.m, self.D0; H = torch.zeros(m * m, D0 * D0, device=DEV); s = g @ at.T
        for lo in range(0, n, 256):
            sl = slice(lo, lo + 256); Q = torch.einsum('ki,nil->nkl', at, torch.einsum('nij,lj->nil', M[sl], at))
            C = p1[sl][:, :, None] * p1[sl][:, None, :] * Q; C.diagonal(dim1=1, dim2=2).add_(p2[sl] * s[sl])
            H.addmm_(C.reshape(-1, m * m).T, (pr.x[sl][:, :, None] * pr.x[sl][:, None, :]).reshape(-1, D0 * D0))
        H = H.view(m, m, D0, D0).permute(0, 2, 1, 3).reshape(m * D0, m * D0).mul_(pr.t * pr.sigma ** 2); H.diagonal().add_(1.); return H

    def uwb(self, phi, p1, at, g, M):
        pr = self.pr; n, m, D0, d = self.n, self.m, self.D0, self.d; J = torch.zeros(m, D0, m * d, device=DEV)
        for k0 in range(0, m, 16):
            ks = slice(k0, k0 + 16)
            for lo in range(0, n, 1024):
                sl = slice(lo, lo + 1024); q = torch.einsum('nij,kj->kni', M[sl], at[ks]); E = (p1[sl][:, ks, None] * pr.x[sl][:, None, :]).permute(1, 2, 0)
                J[ks] += torch.bmm(E, (phi[sl][None, :, :, None] * q[:, :, None, :]).reshape(q.shape[0], q.shape[1], m * d))
        J = J.view(m, D0, m, d); ar = torch.arange(m)
        for lo in range(0, n, 4096):                                              # chunked over contexts: the one-shot einsum needs n x m x D0 doubles (35 GB at n = 262,144)
            sl = slice(lo, lo + 4096); J[ar, :, ar, :] += torch.einsum('nk,ni,nj->kij', p1[sl], pr.x[sl], g[sl])
        return J.reshape(m * D0, m * d).mul_(pr.t * pr.sigma ** 2)

    def hess_S(self, W, c, stats=None):
        pr = self.pr; m, d, D0 = self.m, self.d, self.D0; a = self.a; phi, p1, p2 = self.derivs(W); mb = c['mb']
        at = pr.a + pr.sigma * mb; _, g, M = self.point(phi @ at - self.e0, True); J = self.uwb(phi, p1, at, g, M)
        db = torch.linalg.solve_triangular(c['L'].T, torch.randn(self.Nb, a.nq, device=DEV), upper=True).T                       # nq, Nb
        lin = db @ J.T; Y = torch.linalg.solve_triangular(c['L'], J.T, upper=False); del J; JPJ = Y.T @ Y; del Y
        db = db.view(-1, m, d); gp = self.grad(W, phi, p1, mb[None] + db); gm = self.grad(W, phi, p1, mb[None] - db); gS = .5 * (gp + gm).mean(0)
        full = torch.cat([gp, gm]); full = (full - full.mean(0)).view(-1, m, D0); lin = torch.cat([lin, -lin]).view(-1, m, D0); ns = len(full)
        blk = (torch.einsum('ski,skj->kij', full, full) - torch.einsum('ski,skj->kij', lin, lin)) / (ns - 1)                    # non-linear part of Cov, per-neuron blocks
        H = torch.zeros(m * D0, m * D0, device=DEV)
        for j in range(a.nh):                                                                                                   # E_b U_WW over antithetic pairs
            for sgn in (1., -1.):
                atj = pr.a + pr.sigma * (mb + sgn * db[j]); _, gj, Mj = self.point(phi @ atj - self.e0, True); H += self.uww(p1, p2, atj, gj, Mj) / (2 * a.nh); del Mj
        if stats is not None:
            stats.update(tr_UWW_data=float(H.diagonal().sum()) - m * D0, tr_linear_cov=float(JPJ.diagonal().sum()), tr_nonlinear_cov_blocks=float(blk.diagonal(dim1=1, dim2=2).sum()))
        H -= JPJ; del JPJ; ar = torch.arange(m); H.view(m, D0, m, D0)[ar, :, ar, :] -= blk; return H, gS

    def grad_S(self, W, c, nb):
        phi, p1, _ = self.derivs(W); db = torch.linalg.solve_triangular(c['L'].T, torch.randn(self.Nb, nb, device=DEV), upper=True).T.reshape(-1, self.m, self.d)
        return .5 * (self.grad(W, phi, p1, c['mb'][None] + db) + self.grad(W, phi, p1, c['mb'][None] - db)).mean(0)


def checks(Ft, a):
    """U and U_W at one (W, b) against autograd on the pipeline's own CE action; U_WW and U_Wb against central differences of the
    verified U_W (the pipeline's chunked CE at n > 3072 is not twice differentiable by autograd, so it cannot serve as the reference)."""
    pr = Ft.pr; m, D0, d = Ft.m, Ft.D0, Ft.d; torch.manual_seed(a.seed); W = .5 * torch.randn(m, D0, device=DEV); b = .5 * torch.randn(m, d, device=DEV); CC.RC.M.LOSS = 'ce'
    x = torch.cat([W, b], 1)[None].requires_grad_(True); U = pr.U(x)[0]; g, = torch.autograd.grad(U, x); CC.RC.M.LOSS = 'lnq'; phi, p1, p2 = Ft.derivs(W); at = pr.a + pr.sigma * b
    _, gg, M = Ft.point(phi @ at - Ft.e0, True); gc = Ft.grad(W, phi, p1, b[None])[0]; uu, _ = Ft.U(W, phi, b)
    out = dict(U_rel_err=abs(uu - float(U)) / abs(float(U)), grad_rel_err=float((gc - g[0, :, :D0].reshape(-1)).norm() / gc.norm())); eps = 1e-5
    v = torch.randn(m, D0, device=DEV); v = v / v.norm(); wb = torch.randn(m, d, device=DEV); wb = wb / wb.norm()
    def gW(Wx, bx):
        ph, q1, _ = Ft.derivs(Wx); return Ft.grad(Wx, ph, q1, bx[None])[0]
    fd = (gW(W + eps * v, b) - gW(W - eps * v, b)) / (2 * eps); a1 = Ft.uww(p1, p2, at, gg, M) @ v.reshape(-1); out['uww_rel_err'] = float((a1 - fd).norm() / a1.norm())
    fd = (gW(W, b + eps * wb) - gW(W, b - eps * wb)) / (2 * eps); a2 = Ft.uwb(phi, p1, at, gg, M) @ wb.reshape(-1); out['uwb_rel_err'] = float((a2 - fd).norm() / a2.norm()); return out


def main(a):
    Ft = Fit(a); pr = Ft.pr; m, D0 = Ft.m, Ft.D0; Nw = m * D0; os.makedirs(a.out, exist_ok=True); t0 = time.time()
    ck = checks(Ft, a); print('CHECK', json.dumps(ck), flush=True); json.dump(ck, open(f'{a.out}/checks.json', 'w'), indent=1); assert max(ck['U_rel_err'], ck['grad_rel_err']) < 1e-8 and max(ck['uww_rel_err'], ck['uwb_rel_err']) < 1e-4, 'closed forms disagree with the reference'
    g = torch.load(a.init, map_location=DEV, weights_only=False); mu = g['mu'].double().reshape(-1); Ls = g['Ls'].double()
    Lam = torch.cholesky_inverse(torch.linalg.cholesky(Ls @ Ls.T)); Lam = .5 * (Lam + Lam.T); del Ls, g; hist = []; torch.manual_seed(a.seed + 1)
    def save(mu, Lam, k, name):
        R = torch.linalg.cholesky(Lam); Ls = torch.linalg.solve_triangular(R.T, torch.eye(Nw, device=DEV), upper=True)
        torch.save(dict(mu=mu.cpu(), Ls=Ls.cpu(), logdet=-float(R.diagonal().log().sum()), args=vars(a), iters=k), f'{a.out}/{name}'); del Ls, R
    # Step control (11 December, after the wide-prior fit ran away): G is measured at every iterate; the saved Gaussian is the iterate with
    # the lowest measured G; an iterate whose G is above the best by more than the noise is discarded and the step size halved; the precision
    # is mixed toward the curvature estimate only as far as it stays positive definite (no ridge).
    eta = a.eta; best = None
    with torch.no_grad():
        for k in range(1, a.iters + 2):
            last = k == a.iters + 1; nh = 0 if last else a.hess
            R = torch.linalg.cholesky(Lam); h = a.K // 2; z = torch.randn(h, Nw, device=DEV); z = torch.stack([z, -z], 1).reshape(a.K, Nw)
            X = mu + torch.linalg.solve_triangular(R.T, z.T, upper=True).T; gs, V, wv = [], [], []; Hbar = torch.zeros(Nw, Nw, device=DEV); st = {}
            for i in range(a.K):
                W = X[i].view(m, D0); c = Ft.cond(W); v, _ = Ft.draws(W, c, a.nb); V.append(float(v.mean())); wv.append(float(v.var()))
                if i < nh:
                    H, gi = Ft.hess_S(W, c, st if i == 0 else None); Hbar += H / a.hess; del H
                elif not last:
                    gi = Ft.grad_S(W, c, a.nb)
                if not last: gs.append(gi)
                del c
            Vq = torch.tensor(V, device=DEV) - .5 * z.square().sum(1); hl = float(R.diagonal().log().sum()); G = float(Vq.mean()) + hl; within = sum(wv) / len(wv)
            se = float(Vq.view(h, 2).mean(1).std() / h ** .5)
            row = dict(k=k, G=G, G_se=se, half_var_readout_conditional=.5 * within, half_var_W=.5 * max(0., float(Vq.var()) - within / a.nb), eta=eta, seconds=time.time() - t0)
            if best is None or G < best[0]:
                best = (G, se, mu.clone(), Lam.clone()); save(mu, Lam, k, 'gauss_gvi.pt'); row['saved'] = True
            elif G > best[0] + 2. * (se + best[1]) + 1.:
                mu, Lam = best[2].clone(), best[3].clone(); eta *= .5; row['rejected'] = True; hist.append(row); print(json.dumps(row), flush=True); json.dump(hist, open(f'{a.out}/history.json', 'w')); del Hbar
                if last: break
                continue
            if last:
                if a.savelast: save(mu, Lam, k, 'gauss_last.pt'); row['saved_last'] = True      # streaming fits: keep the final iterate even when its measured G is not the lowest (it was not rejected)
                hist.append(row); print(json.dumps(row), flush=True); json.dump(hist, open(f'{a.out}/history.json', 'w')); break
            gbar = torch.stack(gs).mean(0); Hbar = .5 * (Hbar + Hbar.T); dl = float((Hbar - Lam).norm() / Lam.norm()); eL = eta if a.etaL < 0 else a.etaL * eta / a.eta
            if a.clampL > 0 and eL > 0:                                    # trust region on the precision: eigenvalues of the curvature estimate relative to the current precision kept in [1/c, c]
                Ri = torch.linalg.solve_triangular(R, torch.eye(Nw, device=DEV), upper=False); ev, Q = torch.linalg.eigh(Ri @ Hbar @ Ri.T); del Ri
                row['curv_rel_eig'] = dict(min=float(ev.min()), q01=float(ev[int(.01 * Nw)]), median=float(ev[Nw // 2]), q99=float(ev[int(.99 * Nw)]), max=float(ev.max()), frac_below_half=float((ev < .5).double().mean()), frac_negative=float((ev < 0).double().mean()))
                RQ = R @ Q; Hbar = (RQ * ev.clamp(1. / a.clampL, a.clampL)) @ RQ.T; del RQ, Q; Hbar = .5 * (Hbar + Hbar.T)
            while True:
                Lam_new = (1 - eL) * Lam + eL * Hbar; Rn, info = torch.linalg.cholesky_ex(Lam_new)
                if int(info) == 0: break
                eL *= .5
            step = torch.cholesky_solve(gbar[:, None], Rn)[:, 0]; del Rn; dec = float(gbar @ step)
            if dec > a.clip: step = step * (a.clip / dec) ** .5
            row.update(decrement=dec, dLam_rel=dl, eta_precision=eL, pieces=st)
            hist.append(row); print(json.dumps(row), flush=True); Lam = Lam_new; mu = mu - eta * step; del Hbar; json.dump(hist, open(f'{a.out}/history.json', 'w'))
    print('CEDENSE_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--init', required=True); ap.add_argument('--n', type=int, default=1024); ap.add_argument('--beta', type=float, default=300.)
    ap.add_argument('--gamma', type=float, default=1000.); ap.add_argument('--iters', type=int, default=10); ap.add_argument('--K', type=int, default=24); ap.add_argument('--hess', type=int, default=4)
    ap.add_argument('--nb', type=int, default=8); ap.add_argument('--nq', type=int, default=128); ap.add_argument('--nh', type=int, default=1); ap.add_argument('--eta', type=float, default=.5)
    ap.add_argument('--clip', type=float, default=50.); ap.add_argument('--floor', type=float, default=.05); ap.add_argument('--chunk', type=int, default=512); ap.add_argument('--seed', type=int, default=81)
    ap.add_argument('--vg', type=int, default=0); ap.add_argument('--nxi', type=int, default=8); ap.add_argument('--vgtol', type=float, default=.05); ap.add_argument('--vgeta', type=float, default=.5)
    ap.add_argument('--etaL', type=float, default=-1.); ap.add_argument('--clampL', type=float, default=0.); ap.add_argument('--savelast', type=int, default=0)
    main(ap.parse_args())
