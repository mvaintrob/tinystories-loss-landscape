"""Ladder of readout conditionals for the joint (W, A) true-CE Ansatz  q(W, b) = q(W) x N(b; m(W), H(W)^-1), one fitted q(W), same W draws,
same readout noise and same posterior samples for every rung, so that differences between rungs are paired.

Every rung is a deterministic map W -> (m, H), hence a proper density; V = U_CE + log q is exact for each. With phi_n(W) the features,
t = beta/n, sigma^2 = 1/gamma, and (e_n, M_n) the first and second derivative of context n's CE in the output displacement:
    H = I + t sigma^2 sum_n phi_n phi_n^T (x) M_n,     grad_b U = b + t sigma sum_n phi_n (x) e_n.
Explicit rungs (one matrix inversion per W, no iteration):
  newton1   : (e, M) at b = 0 for this W; m = -H^-1 grad(0).                      One Newton step from the prior mean.
  ref_ckpt  : (e, M) fixed at the trained weights (W = 0, b = 0), e expanded to first order: quadratic twin of CE at the checkpoint.
  ref_mode  : the same, expanded at (mu, mode of b at mu), mu = centre of q(W):      quadratic twin re-centred on the Ansatz.
  ref_sc    : the same with (e, M) replaced by their averages over the self-consistent readout Gaussian at mu.
Iterated rungs:
  newton2   : two undamped Newton steps from b = 0 (H at the first iterate).
  mode      : Newton to the mode, H there (cecond.py --vg 0).
  sc        : self-consistent Gaussian (cecond.py --vg), the Ansatz used so far.
Polynomial rungs (expansion of the sc conditional in W around mu):
  const     : (m, H) frozen at mu: W and b independent.
  lin       : m linear in W - mu (response of the self-consistent mean at fixed covariance), H frozen: a JOINT GAUSSIAN in (W, b).
  lin_Hsc   : the linear mean with the W-dependent sc precision.
Output per rung: G = E_q V, E_p V at posterior samples, J = G - E_p V = KL(q||p) + KL(p||q) (no free energy), paired differences to 'sc';
with a free energy (annealing results under --ce, or --F) the two KLs.
Usage: cecond_ladder.py --out <json> --n --beta --gamma --ce <dir with ref/samples.pt> --q <W gauss .pt> [--K 16 --nb 8 --fwd 48 --vg 8 --nxi 16 --F 0]
       (env as for cecond.py: TS_LOSS=lnq TS_GAMMA TS_BETA TS_PREP TS_ROOT TS_CODE)
"""
import argparse, json, os, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cecond as CC
DEV = 'cuda'
RUNGS = ('newton1', 'ref_ckpt', 'ref_mode', 'ref_sc', 'newton2', 'mode', 'sc', 'const', 'lin', 'lin_Hsc')


class Ladder:
    def __init__(s, C, mu, a):
        s.C = C; s.a = a; pr = C.pr; s.pr = pr; s.m, s.d, s.t, s.sg = C.m, C.d, pr.t, pr.sigma; s.mu = mu
        nx = a.nxi; gen = torch.Generator(device=DEV); gen.manual_seed(4242); xi = torch.randn(C.Nb, nx // 2, device=DEV, generator=gen); s.xi = torch.cat([xi, -xi], 1)   # as cecond.cond
        z = torch.zeros(C.n, s.d, device=DEV); _, g0, M0 = C.point(z, True); s.ref = dict(ckpt=(z, g0, M0))
        phi = s.feat(mu.view(s.m, -1)); b, L, _ = s._cond(phi); s.b_mode_mu = b; vm = phi @ (pr.a + s.sg * b) - C.e0; _, gm, Mm = C.point(vm, True); s.ref['mode'] = (vm, gm, Mm)
        bs, Ls, _ = s.selfc(phi, b, L); vs = phi @ (pr.a + s.sg * bs) - C.e0; gb, Mb = s.avg(phi, bs, Ls, True); s.ref['sc'] = (vs, gb, Mb)
        s.b_mu, s.L_mu, s.hl_mu = bs, Ls, float(Ls.diagonal().log().sum()); s.db_mu = torch.linalg.solve_triangular(Ls.T, s.xi, upper=True).T.reshape(nx, s.m, s.d)
        s.centre = dict(mode_minus_sc_rms=float((b - bs).square().mean().sqrt()), b_sc_rms=float(bs.square().mean().sqrt()))

    def feat(s, W): return F.gelu(s.pr.u + s.sg * s.pr.x @ W.T, approximate='tanh')

    def prec(s, phi, M):
        """Cholesky factor of I + t sigma^2 sum_n phi_n phi_n^T (x) M_n."""
        P = s._P(phi, M); L = torch.linalg.cholesky(P); del P; return L

    def gradb(s, phi, b, want_M=False):
        l, g, M = s.C.point(phi @ (s.pr.a + s.sg * b) - s.C.e0, want_M); return (b + s.t * s.sg * phi.T @ g).reshape(-1), M

    def solve(s, L, v): return torch.cholesky_solve(v[:, None], L)[:, 0].view(s.m, s.d)

    def _cond(s, phi, iters=20, tol=1e-3):
        """Damped Newton to the mode of b | W (same algorithm and tolerances as cecond.CE.cond, with phi given)."""
        C = s.C; b = torch.zeros(s.m, s.d, device=DEV); U = lambda bb: .5 * float(bb.square().sum()) + s.t * float(C.point(phi @ (s.pr.a + s.sg * bb) - C.e0)[0].sum())
        for it in range(iters + 1):
            grad, M = s.gradb(phi, b, True); L = s.prec(phi, M); del M; step = s.solve(L, grad); dec = float(grad @ step.reshape(-1))
            if dec < tol or it == iters: break
            lam = 1.; Ub = U(b)
            while lam > 1e-4:
                bn = b - lam * step
                if U(bn) <= Ub - .25 * lam * dec: break
                lam *= .5
            b = bn
        return b, L, it

    def avg(s, phi, b, L, want_M):
        nx = s.a.nxi; db = torch.linalg.solve_triangular(L.T, s.xi, upper=True).T.reshape(nx, s.m, s.d); gb = 0.; Mb = 0.
        for j in range(nx):
            _, g, M = s.C.point(phi @ (s.pr.a + s.sg * (b + db[j])) - s.C.e0, want_M); gb = gb + g / nx
            if want_M: Mb = Mb + M / nx; del M
        return gb, (Mb if want_M else None)

    def selfc(s, phi, b, L):
        """Self-consistent Gaussian from the mode (b, L): the loop of cecond.CE.cond, including its stopping rule on the objective."""
        C = s.C; nx = s.a.nxi; obj = []; eta = s.a.vgeta
        for k in range(s.a.vg):
            db = torch.linalg.solve_triangular(L.T, s.xi, upper=True).T.reshape(nx, s.m, s.d); gb = 0.; Mb = 0.; Ub = 0.
            for j in range(nx):
                bj = b + db[j]; l, g, M = C.point(phi @ (s.pr.a + s.sg * bj) - C.e0, True); gb = gb + g / nx; Mb = Mb + M / nx; Ub += (.5 * float(bj.square().sum()) + s.t * float(l.sum())) / nx; del M
            obj.append(Ub + float(L.diagonal().log().sum()))
            if k and abs(obj[-1] - obj[-2]) < s.a.vgtol: break
            Ln = torch.linalg.cholesky(eta * s._P(phi, Mb) + (1 - eta) * (L @ L.T)); del Mb
            grad = (b + s.t * s.sg * phi.T @ gb).reshape(-1); b = b - eta * s.solve(Ln, grad); L = Ln
        return b, L, k + 1

    def _P(s, phi, M):
        m, d = s.m, s.d; T = torch.zeros(m * m, d * d, device=DEV)
        for lo in range(0, s.C.n, 512):
            ph = phi[lo:lo + 512]; T.addmm_((ph[:, :, None] * ph[:, None, :]).reshape(len(ph), m * m).T, M[lo:lo + 512].reshape(len(ph), d * d))
        P = T.view(m, m, d, d).permute(0, 2, 1, 3).reshape(s.C.Nb, s.C.Nb).mul_(s.t * s.sg ** 2); del T; P.diagonal().add_(1.); return P

    def twin(s, phi, key):
        """Quadratic expansion of every context's CE at the fixed reference displacement: one inversion."""
        vr, g, M = s.ref[key]; d0 = phi @ s.pr.a - s.C.e0 - vr; grad0 = (s.t * s.sg * phi.T @ (g + torch.einsum('nij,nj->ni', M, d0))).reshape(-1); L = s.prec(phi, M); return -s.solve(L, grad0), L

    def fbar(s, W):
        """Readout gradient averaged over the frozen self-consistent Gaussian at mu, as a function of W (the b term is constant)."""
        phi = s.feat(W); out = 0.
        for j in range(s.a.nxi):
            _, g, _ = s.C.point(phi @ (s.pr.a + s.sg * (s.b_mu + s.db_mu[j])) - s.C.e0); out = out + (s.t * s.sg * phi.T @ g).reshape(-1) / s.a.nxi
        return out

    @torch.no_grad()
    def rungs(s, W):
        """W (m, D0) -> {rung: (mean (m,d), Cholesky factor of the precision)}, features, diagnostics."""
        phi = s.feat(W); out = {}; z = torch.zeros(s.m, s.d, device=DEV)
        g0, M = s.gradb(phi, z, True); L1 = s.prec(phi, M); del M; b1 = -s.solve(L1, g0); out['newton1'] = (b1, L1)
        g1, M = s.gradb(phi, b1, True); L2 = s.prec(phi, M); del M; out['newton2'] = (b1 - s.solve(L2, g1), L2)
        for k in ('ckpt', 'mode', 'sc'): out['ref_' + k] = s.twin(phi, k)
        bm, Lm, it = s._cond(phi); out['mode'] = (bm, Lm); bs, Ls, vgit = s.selfc(phi, bm, Lm); out['sc'] = (bs, Ls)
        e = s.a.fd; dW = W - s.mu.view_as(W); dF = (s.fbar(s.mu.view_as(W) + e * dW) - s.fbar(s.mu.view_as(W) - e * dW)) / (2 * e); bl = s.b_mu - s.solve(s.L_mu, dF)
        out['const'] = (s.b_mu, s.L_mu); out['lin'] = (bl, s.L_mu); out['lin_Hsc'] = (bl, Ls)
        return out, phi, dict(newton=it, vg_iters=vgit)


def main(a):
    C = CC.CE(a); pr = C.pr; m, D, D0, d = pr.m, pr.D, pr.D0, pr.d; Nw = m * D0; t0 = time.time()
    g = torch.load(a.q, map_location=DEV, weights_only=False); Ls = g['Ls'].double(); mu = g['mu'].double().reshape(-1); ld = float(g['logdet']); up = float(Ls.tril(-1).abs().max()) == 0. and float(Ls.triu(1).abs().max()) > 0.
    nlq = lambda X: .5 * torch.linalg.solve_triangular(Ls, (X - mu).T, upper=up).T.square().sum(1) + ld
    with torch.no_grad(): LD = Ladder(C, mu, a)
    print(f'[{time.time() - t0:5.0f}s] centre', json.dumps(LD.centre), flush=True)
    with torch.no_grad():                                                   # check: my mode / sc reproduce cecond.CE.cond at one W
        torch.manual_seed(a.seed); z = torch.randn(a.K, Nw, device=DEV); X = mu + z @ Ls.T; W0 = X[0].view(m, D0); c = C.cond(W0); r, phi, _ = LD.rungs(W0); pm = LD.feat(mu.view(m, D0))
        ck = dict(sc_mean_vs_cecond=float((r['sc'][0] - c['mb']).abs().max()), sc_chol_vs_cecond=float((r['sc'][1] - c['L']).abs().max()), sc_mean_rms=float(c['mb'].square().mean().sqrt()),
                  ref_sc_at_centre_rms_diff=float((LD.twin(pm, 'sc')[0] - LD.b_mu).square().mean().sqrt()), ref_mode_at_centre_rms_diff=float((LD.twin(pm, 'mode')[0] - LD.b_mode_mu).square().mean().sqrt()))
        del c, r
    print('CHECK', json.dumps(ck), flush=True); assert ck['sc_mean_vs_cecond'] < 1e-8 and ck['sc_chol_vs_cecond'] < 1e-8, 'ladder disagrees with cecond'
    out = dict(args=vars(a), check=ck, centre=LD.centre, rungs={}); Fce = a.F if a.F else None
    if all(os.path.exists(f'{a.ce}/temper_{k}/result.json') for k in ('fwd', 'rev')):
        f = [json.load(open(f'{a.ce}/temper_{k}/result.json'))['F_ais'] for k in ('fwd', 'rev')]; Fce = .5 * (f[0] + f[1]); out['F_ce'] = dict(fwd=f[0], rev=f[1], mean=Fce)

    @torch.no_grad()
    def score_q(W, gen):
        r, phi, dg = LD.rungs(W); xi = torch.randn(C.Nb, a.nb, device=DEV, generator=gen); res = {}
        for k, (mb, L) in r.items():
            db = torch.linalg.solve_triangular(L.T, xi, upper=True).T.reshape(a.nb, m, d); hl = float(L.diagonal().log().sum())
            res[k] = [C.U(W, phi, mb + db[j])[0] - .5 * float(xi[:, j].square().sum()) + hl for j in range(a.nb)]
        return res, dg

    @torch.no_grad()
    def score_p(W, b):
        r, phi, dg = LD.rungs(W); u, l = C.U(W, phi, b)
        return {k: u - .5 * float((L.T @ (b - mb).reshape(-1)).square().sum()) + float(L.diagonal().log().sum()) for k, (mb, L) in r.items()}, l

    gen = torch.Generator(device=DEV); gen.manual_seed(a.seed + 1); Vq = {k: [] for k in RUNGS}; nq = nlq(X)
    for j in range(a.K):
        res, dg = score_q(X[j].view(m, D0), gen)
        for k in RUNGS: Vq[k].append(res[k])
        print(f'[{time.time() - t0:5.0f}s] q draw {j + 1}/{a.K} newton {dg["newton"]} vg {dg["vg_iters"]}  ' + '  '.join(f'{k} {sum(res[k]) / a.nb - float(nq[j]):.2f}' for k in RUNGS), flush=True)
    Vq = {k: torch.tensor(v, dtype=torch.float64) - nq.cpu()[:, None] for k, v in Vq.items()}                       # (K, nb)
    rs = torch.load(f'{a.ce}/ref/samples.pt'); B, Sn = rs.shape[:2]; keep = torch.arange(Sn // 4, Sn); per = max(1, a.fwd // B)
    Xp = rs[:, keep[torch.linspace(0, len(keep) - 1, per).round().long()]].reshape(-1, m, D).double().to(DEV); del rs; Vp = {k: [] for k in RUNGS}; npq = nlq(Xp[:, :, :D0].reshape(len(Xp), Nw))
    for j in range(len(Xp)):
        res, l = score_p(Xp[j, :, :D0].contiguous(), Xp[j, :, D0:])
        for k in RUNGS: Vp[k].append(res[k])
        if j % 8 == 7: print(f'[{time.time() - t0:5.0f}s] posterior sample {j + 1}/{len(Xp)}  ' + '  '.join(f'{k} {res[k] - float(npq[j]):.2f}' for k in RUNGS), flush=True)
    Vp = {k: (torch.tensor(v, dtype=torch.float64) - npq.cpu()).view(B, -1) for k, v in Vp.items()}                 # (chains, per)
    se_q = lambda v: float(v.mean(1).std() / v.shape[0] ** .5); se_p = lambda v: float(v.mean(1).std() / v.shape[0] ** .5)
    for k in RUNGS:
        G, E = float(Vq[k].mean()), float(Vp[k].mean()); dq = Vq[k] - Vq['sc']; dp = Vp[k] - Vp['sc']
        r = dict(G=G, G_se=se_q(Vq[k]), EpV=E, EpV_se=se_p(Vp[k]), J=G - E, J_se=(se_q(Vq[k]) ** 2 + se_p(Vp[k]) ** 2) ** .5, half_var_readout=.5 * float(Vq[k].var(1).mean()), sd_V_under_p=float(Vp[k].std()),
                 dG_vs_sc=float(dq.mean()), dG_se=se_q(dq), dEpV_vs_sc=float(dp.mean()), dEpV_se=se_p(dp), dJ_vs_sc=float(dq.mean() - dp.mean()), dJ_se=(se_q(dq) ** 2 + se_p(dp) ** 2) ** .5)
        if Fce is not None: r.update(KL_q_p=G - Fce, KL_p_q=Fce - E)
        out['rungs'][k] = r; print(k, json.dumps(r), flush=True)
    json.dump(out, open(a.out, 'w'), indent=1); torch.save(dict(Vq=Vq, Vp=Vp), a.out.replace('.json', '_V.pt')); print('LADDER_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--q', required=True); ap.add_argument('--ce', required=True); ap.add_argument('--n', type=int, default=4096)
    ap.add_argument('--beta', type=float, default=3000.); ap.add_argument('--gamma', type=float, default=1e4); ap.add_argument('--K', type=int, default=16); ap.add_argument('--fwd', type=int, default=48)
    ap.add_argument('--nb', type=int, default=8); ap.add_argument('--chunk', type=int, default=512); ap.add_argument('--seed', type=int, default=71); ap.add_argument('--F', type=float, default=0.)
    ap.add_argument('--vg', type=int, default=8); ap.add_argument('--nxi', type=int, default=16); ap.add_argument('--vgtol', type=float, default=.05); ap.add_argument('--vgeta', type=float, default=.5); ap.add_argument('--fd', type=float, default=1e-2)
    main(ap.parse_args())
