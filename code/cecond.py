"""CE-native closed-form-ish Ansatz on the joint (W, A) target with TRUE cross-entropy, LayerNorm-free:
    q(W, b) = q(W) x N(b; m(W), H(W)^-1)
m(W) = mode of the readout conditional under CE at this W (damped Newton; the conditional is log-concave because CE is convex in the
logits and the logits are affine in b), H(W) = I + t sigma^2 sum_n (phi_n phi_n^T) (x) M_n = exact CE Hessian in b at the mode.
V(W, b) = U_CE(W, b) + log q(W) + log N(b | W) = U_CE(W, b) - nlq(W) - |xi|^2/2 + logdet H / 2,   b = m + L^-T xi.
Under q (K draws of W, --nb readout draws each):  G = E V >= F_CE;  Var V = E_W Var_xi V  (readout conditional not Gaussian)
                                                                           + Var_W E_xi V  (q(W) against the Ansatz's own W target).
With CE truth (--ce: ref/ chains, temper_*/): KL(q || p) = G - F, KL(p || q) = F - E_p V at chain samples.
Usage: cecond.py --out <json> --n --beta --gamma [--ce <dir>] --q name=<W gauss .pt> ...   (env as for regcond.py, TS_LOSS=lnq)
"""
import argparse, json, os, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regcond as RC
CC_bar = RC.bar
DEV = 'cuda'


class CE:
    def __init__(self, a):
        self.pr, _, _ = RC.setup(a); pr = self.pr; self.a = a; self.n, self.m, self.D0, self.d = pr.n, pr.m, pr.D0, pr.d; self.Nb = pr.m * pr.d; self.e0 = pr.phi0 @ pr.a

    def point(self, v, want_M=False):
        """v (n,d) rotated output displacement -> per-context CE (n,), gradient (n,d) and Hessian (n,d,d) in v."""
        pr = self.pr; z = pr.z0 + v @ pr.Tm; L, G, Ms = [], [], []; ck = 64 if want_M else 512
        for lo in range(0, self.n, ck):
            lg = z[lo:lo + ck] @ pr.Um; yy = pr.y[lo:lo + ck]; L.append(lg.logsumexp(-1) - lg.gather(-1, yy[:, None])[:, 0]); pp = lg.softmax(-1); mu = pp @ pr.Um.T
            if want_M:
                Mx = (pr.Um[None] * pp[:, None, :]) @ pr.Um.T - mu[:, :, None] * mu[:, None, :]; Ms.append(pr.Tm @ Mx @ pr.Tm.T)
            pp[torch.arange(len(yy)), yy] -= 1.; G.append(pp @ pr.Um.T @ pr.Tm.T)
        return torch.cat(L), torch.cat(G), (torch.cat(Ms) if want_M else None)

    def U(self, W, phi, b):
        """Joint CE action at (W, b (m,d)); also mean CE."""
        l, _, _ = self.point(phi @ (self.pr.a + self.pr.sigma * b) - self.e0); return .5 * float(W.square().sum()) + .5 * float(b.square().sum()) + self.pr.t * float(l.sum()), float(l.mean())

    @torch.no_grad()
    def cond(self, W, b0=None, iters=20, tol=1e-3):
        pr = self.pr; m, d, t, sg = self.m, self.d, pr.t, pr.sigma; phi = F.gelu(pr.u + sg * pr.x @ W.T, approximate='tanh'); b = torch.zeros(m, d, device=DEV) if b0 is None else b0.clone()
        for it in range(iters + 1):
            l, g, M = self.point(phi @ (pr.a + sg * b) - self.e0, True); Ub = .5 * float(b.square().sum()) + t * float(l.sum()); grad = (b + t * sg * phi.T @ g).reshape(-1)
            T = torch.zeros(m * m, d * d, device=DEV)
            for lo in range(0, self.n, 512):
                ph = phi[lo:lo + 512]; T.addmm_((ph[:, :, None] * ph[:, None, :]).reshape(len(ph), m * m).T, M[lo:lo + 512].reshape(len(ph), d * d))
            P = T.view(m, m, d, d).permute(0, 2, 1, 3).reshape(self.Nb, self.Nb).mul_(t * sg ** 2); del T, M; P.diagonal().add_(1.); L = torch.linalg.cholesky(P); del P
            step = torch.cholesky_solve(grad[:, None], L)[:, 0]; dec = float(grad @ step)
            if dec < tol or it == iters: break
            lam = 1.
            while lam > 1e-4:
                bn = b - lam * step.view(m, d); ln_, _, _ = self.point(phi @ (pr.a + sg * bn) - self.e0)
                if .5 * float(bn.square().sum()) + t * float(ln_.sum()) <= Ub - .25 * lam * dec: break
                lam *= .5
            b = bn
        out = dict(mb=b, L=L, hl=float(L.diagonal().log().sum()), phi=phi, newton=it, dec=dec, U_mode=.5 * float(W.square().sum()) + Ub, ce_mode=float(l.mean()))
        vg = getattr(self.a, 'vg', 0)
        if vg:                                                      # variational Gaussian for b | W: centre and precision made self-consistent,
            nx = self.a.nxi; gen = torch.Generator(device=DEV); gen.manual_seed(4242)      # E grad_b U = 0, P = E hess_b U under N(b, P^-1); fixed antithetic xi
            xi = torch.randn(self.Nb, nx // 2, device=DEV, generator=gen); xi = torch.cat([xi, -xi], 1); obj = []
            for k in range(vg):
                db = torch.linalg.solve_triangular(L.T, xi, upper=True).T.reshape(nx, m, d); gb = 0.; Mb = 0.; Ub = 0.
                for j in range(nx):
                    bj = b + db[j]; l, g, M = self.point(phi @ (pr.a + sg * bj) - self.e0, True); gb = gb + g / nx; Mb = Mb + M / nx; Ub += (.5 * float(bj.square().sum()) + t * float(l.sum())) / nx; del M
                obj.append(Ub + float(L.diagonal().log().sum()))
                if k and abs(obj[-1] - obj[-2]) < self.a.vgtol: break
                T = torch.zeros(m * m, d * d, device=DEV)
                for lo in range(0, self.n, 512):
                    ph = phi[lo:lo + 512]; T.addmm_((ph[:, :, None] * ph[:, None, :]).reshape(len(ph), m * m).T, Mb[lo:lo + 512].reshape(len(ph), d * d))
                P = T.view(m, m, d, d).permute(0, 2, 1, 3).reshape(self.Nb, self.Nb).mul_(t * sg ** 2); del T, Mb; P.diagonal().add_(1.)
                eta = self.a.vgeta; P = eta * P + (1 - eta) * (L @ L.T); Ln = torch.linalg.cholesky(P); del P
                grad = (b + t * sg * phi.T @ gb).reshape(-1); b = b - eta * torch.cholesky_solve(grad[:, None], Ln)[:, 0].view(m, d); L = Ln
            out.update(mb=b, L=L, hl=float(L.diagonal().log().sum()), vg_obj=obj, vg_iters=k + 1)
        return out

    @torch.no_grad()
    def draws(self, W, c, nb, keep=None):
        """nb readout draws from the Laplace conditional: returns U_CE - |xi|^2/2 + hl per draw, and mean CE. keep: list that receives the drawn joint states (m, D)."""
        xi = torch.randn(self.Nb, nb, device=DEV); db = torch.linalg.solve_triangular(c['L'].T, xi, upper=True).T.reshape(nb, self.m, self.d); out, ce = [], []
        for j in range(nb):
            u, l = self.U(W, c['phi'], c['mb'] + db[j]); out.append(u - .5 * float(xi[:, j].square().sum()) + c['hl']); ce.append(l)
            if keep is not None: keep.append(torch.cat([W, c['mb'] + db[j]], 1).cpu())
        return torch.tensor(out, device=DEV), sum(ce) / nb


def main(a):
    C = CE(a); pr = C.pr; m, D, D0, d = pr.m, pr.D, pr.D0, pr.d; Nw = m * D0; t0 = time.time(); out = dict(args=vars(a), q={}); cands = {} if os.environ.get('CECOND_NOPRIOR') else {'prior': None}; dump = dict(q={})
    for spec in a.q:
        nm, path = spec.split('=', 1); g = torch.load(path, map_location=DEV, weights_only=False); Ls = g['Ls'].double()
        cands[nm] = dict(mu=g['mu'].double().reshape(-1), Ls=Ls, ld=float(g['logdet']), up=float(Ls.tril(-1).abs().max()) == 0. and float(Ls.triu(1).abs().max()) > 0.)
    def nlq(g, X):
        return .5 * X.square().sum(1) if g is None else .5 * torch.linalg.solve_triangular(g['Ls'], (X - g['mu']).T, upper=g['up']).T.square().sum(1) + g['ld']
    save = lambda: json.dump(out, open(a.out, 'w'), indent=1); Fce = None
    if a.ce:
        if all(os.path.exists(f'{a.ce}/temper_{k}/result.json') for k in ('fwd', 'rev')):
            f = [json.load(open(f'{a.ce}/temper_{k}/result.json'))['F_ais'] for k in ('fwd', 'rev')]; Fce = .5 * (f[0] + f[1]); out['F_ce'] = dict(fwd=f[0], rev=f[1], mean=Fce)
        rs = torch.load(f'{a.ce}/ref/samples.pt'); B, Sn = rs.shape[:2]; keep = torch.arange(Sn // 4, Sn); per = max(1, a.fwd // B)
        Xp = rs[:, keep[torch.linspace(0, len(keep) - 1, per).round().long()]].reshape(-1, m, D).double().to(DEV); del rs; Vp, cep, xi2 = [], [], []
        for j in range(len(Xp)):
            W = Xp[j, :, :D0].contiguous(); b = Xp[j, :, D0:]; c = C.cond(W); u, l = C.U(W, c['phi'], b); x2 = float((c['L'].T @ (b - c['mb']).reshape(-1)).square().sum())
            Vp.append(u - .5 * x2 + c['hl']); cep.append(l); xi2.append(x2 / C.Nb)
            if os.environ.get('CECOND_VERBOSE'): print(f'[{time.time() - t0:5.0f}s] sample {j} newton {c["newton"]} vg_iters {c.get("vg_iters")} V {Vp[-1]:.2f} xi2/Nb {xi2[-1]:.4f}', flush=True)
            del c
            if j % 16 == 15: print(f'[{time.time() - t0:5.0f}s] posterior sample {j + 1}/{len(Xp)} xi2/Nb {xi2[-1]:.4f}', flush=True)
        Vp = torch.tensor(Vp, device=DEV); Wp = Xp[:, :, :D0].reshape(len(Xp), Nw)
        out['ce_posterior'] = dict(samples=len(Xp), chains=B, ce_mean=float(torch.tensor(cep).mean()), beta_loss=pr.n * pr.t * float(torch.tensor(cep).mean()),
                                   readout_xi2_over_Nb=float(torch.tensor(xi2).mean()), readout_xi2_sd=float(torch.tensor(xi2).std()))
        print('CE POSTERIOR', json.dumps(out['ce_posterior']), flush=True); save(); dump['post'] = dict(Z=Xp.cpu(), chains=B, ce=torch.tensor(cep), V_raw=Vp.cpu())
    for nm, g in cands.items():
        torch.manual_seed(a.seed); z = torch.randn(a.K, Nw, device=DEV); X = z if g is None else g['mu'] + z @ g['Ls'].T; Vm, Vv, ce, nw = [], [], [], []; st = [] if a.dump else None; Vd = []
        for j in range(a.K):
            W = X[j].view(m, D0); c = C.cond(W); v, l = C.draws(W, c, a.nb, st); Vd.append(v.cpu()); Vm.append(float(v.mean())); Vv.append(float(v.var())); ce.append(l); nw.append(c['newton']); del c
        Vm = torch.tensor(Vm, device=DEV) - nlq(g, X); within = float(torch.tensor(Vv).mean()); between = max(0., float(Vm.var()) - within / a.nb)
        r = dict(G=float(Vm.mean()), G_se=float(Vm.std() / a.K ** .5), half_var_readout_conditional=.5 * within, half_var_W=.5 * between, half_var_total=.5 * (within + between),
                 ce_mean_under_q=float(torch.tensor(ce).mean()), newton_steps=float(torch.tensor(nw, dtype=torch.float64).mean()))
        if a.ce:
            vp = Vp - nlq(g, Wp); fb = CC_bar(Vm, vp, B); r.update(F_bar=fb, KL_q_p_bar=r['G'] - fb['F'], KL_p_q_bar=fb['F'] - float(vp.mean()), KL_p_q_se=float(vp.view(B, -1).mean(1).std() / B ** .5),
                                                             complexity_bar=fb['F'] - out['ce_posterior']['beta_loss'])
        if Fce is not None:
            r.update(KL_q_p=dict(kl=r['G'] - Fce, se=r['G_se']), KL_p_q=dict(kl=Fce - float(vp.mean()), se=float(vp.view(B, -1).mean(1).std() / B ** .5), half_var=.5 * float(vp.var())))
        out['q'][nm] = r; print(f'[{time.time() - t0:5.0f}s] {nm}', json.dumps(r), flush=True); save()
        if a.dump:                                                  # per-draw states and V (= U_n + log q), for scoring against another posterior (jq.py)
            dump['q'][nm] = dict(Z=torch.stack(st).view(a.K, a.nb, m, D), V=torch.stack(Vd) - nlq(g, X).cpu()[:, None], vp=(Vp - nlq(g, Wp)).cpu() if a.ce else None); torch.save(dump, a.dump)
    print('CECOND_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--q', action='append', default=[]); ap.add_argument('--ce', default=''); ap.add_argument('--n', type=int, default=1024)
    ap.add_argument('--beta', type=float, default=300.); ap.add_argument('--gamma', type=float, default=1000.); ap.add_argument('--K', type=int, default=32); ap.add_argument('--fwd', type=int, default=64)
    ap.add_argument('--nb', type=int, default=8); ap.add_argument('--chunk', type=int, default=512); ap.add_argument('--seed', type=int, default=71)
    ap.add_argument('--vg', type=int, default=0); ap.add_argument('--nxi', type=int, default=8); ap.add_argument('--vgtol', type=float, default=.05); ap.add_argument('--vgeta', type=float, default=.5); ap.add_argument('--dump', default='')
    main(ap.parse_args())
