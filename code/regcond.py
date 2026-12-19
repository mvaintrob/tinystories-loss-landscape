"""Regression-based Ansatz on the JOINT (W, A) target. Quadratic twin (TS_LOSS=lnq), LayerNorm-free, readout free.

State per neuron: incoming weights w (D0) and readout perturbation b (d), both N(0, 1) a priori. For context n
    v_n = a^T (phi_n(W) - phi0_n) + sigma b^T phi_n(W)        (displacement of the block output; affine in b)
    L_n = base_n + ghat_n . v_n + v_n^T Hhat_n v_n / 2         (exact second-order expansion of CE in the block output)
so given W the readout has an exactly Gaussian conditional (Bayesian linear regression of the output on the features):
    b | W ~ N(-P^-1 rho, P^-1),   P(W) = I + t sigma^2 sum_n (phi_n phi_n^T) (x) Hhat_n,   rho = t sigma sum_n phi_n (x) (ghat_n + Hhat_n e_n)
and the W marginal is exp(-S(W)) with   S(W) = |W|^2/2 + t sum_n [base_n + ghat_n.e_n + e_n^T Hhat_n e_n / 2] - rho^T P^-1 rho / 2 + logdet P / 2.
Ansatz = q(W) x this exact conditional, so every joint KL equals the KL between W marginals:
    KL(q || p) = E_q[S + log q] - F,      KL(p || q) = F - E_p[S + log q],      F = -log E_prior exp(-beta L)   (joint, from annealing).
Also per draw: KL(N(0, I) || p(b | W)), i.e. what replacing the regression conditional by the readout prior would cost.
Usage: regcond.py --src <joint truth dir: ref/, temper_*/> --out <json> --n --beta --gamma --q name=<W-only gauss .pt> ...
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.environ.get('TS_CODE', '/workspace/ts_meanfield_20261206'))
import torch, torch.nn.functional as F
import mf as M
DEV = 'cuda'; T0 = time.time()


def st(v):
    v = torch.as_tensor(v, dtype=torch.float64).reshape(-1); return dict(mean=float(v.mean()), se=float(v.std() / len(v) ** .5) if len(v) > 1 else None, var=float(v.var()) if len(v) > 1 else None, n=len(v))


def bar(vq, vp, B=1):
    """Free energy from both sample sets at once (Bennett acceptance ratio): V = log q - log p~ at draws from q (vq) and at posterior samples (vp).
    Solves sum_q 1/(1 + e^(M + V - F)) = sum_p 1/(1 + e^(-M - V + F)), M = log(nq / np). Error: jackknife over the B chains and over 8 groups of q draws."""
    def solve(vq, vp):
        M = math.log(len(vq) / len(vp)); lo, hi = float(min(vq.min(), vp.min())) - 20., float(max(vq.max(), vp.max())) + 20.
        for _ in range(80):
            F = .5 * (lo + hi); d = float(torch.sigmoid(-(M + vq - F)).sum() - torch.sigmoid(M + vp - F).sum())
            lo, hi = (lo, F) if d > 0 else (F, hi)
        return .5 * (lo + hi)
    F = solve(vq, vp); jk = []
    if B > 1:
        vpc = vp.view(B, -1); jk += [solve(vq, torch.cat([vpc[:i], vpc[i + 1:]]).reshape(-1)) for i in range(B)]
    g = len(vq) // 8; jq = [solve(torch.cat([vq[:i * g], vq[(i + 1) * g:]]), vp) for i in range(8)] if g else []
    se2 = sum((len(x) - 1) / len(x) * sum((y - sum(x) / len(x)) ** 2 for y in x) for x in (jk, jq) if len(x) > 1)
    return dict(F=F, se=se2 ** .5)


def setup(a):
    assert M.LOSS == 'lnq' and not M.FIXA and not M.FIXW
    pr = M.Problem(a.n, a.beta, a.gamma); assert pr.ln_fixed            # pr.Mz is None above 70,000 contexts: cond() below (twin conditional) is then unusable; the CE classes never touch it
    n, m, D, D0, d = pr.n, pr.m, pr.D, pr.D0, pr.d; Nw, Nb = m * D0, m * d; t, sg = pr.t, pr.sigma
    Tm = pr.V.T @ (torch.eye(d, device=DEV) - 1. / d) @ torch.diag(pr.lnp[0]); ghat = pr.gz @ Tm.T; const = t * float(pr.base.sum())

    @torch.no_grad()
    def cond(W, want_trinv=False):
        """W (m, D0) -> collapsed action S and the exact readout conditional."""
        phi = F.gelu(pr.u + sg * pr.x @ W.T, approximate='tanh'); e = (phi - pr.phi0) @ pr.a
        T = torch.zeros(m * m, d * d, device=DEV); rho = torch.zeros(m, d, device=DEV); A0 = 0.
        for lo in range(0, n, a.chunk):
            ph = phi[lo:lo + a.chunk]; Hh = Tm @ pr.Mz[lo:lo + a.chunk] @ Tm.T; ee = e[lo:lo + a.chunk]; He = torch.einsum('nij,nj->ni', Hh, ee)
            A0 += float((ghat[lo:lo + a.chunk] * ee).sum() + .5 * (ee * He).sum()); rho += ph.T @ (ghat[lo:lo + a.chunk] + He)
            T.addmm_((ph[:, :, None] * ph[:, None, :]).reshape(len(ph), m * m).T, Hh.reshape(len(ph), d * d))
        P = T.view(m, m, d, d).permute(0, 2, 1, 3).reshape(Nb, Nb).mul_(t * sg ** 2); del T; P.diagonal().add_(1.); trP = float(P.diagonal().sum())
        rho = (t * sg) * rho.reshape(-1); A0 = t * A0; L = torch.linalg.cholesky(P)
        y = torch.linalg.solve_triangular(L, rho[:, None], upper=False)[:, 0]; hl = float(L.diagonal().log().sum()); q2 = float(y.square().sum())
        mb = -torch.linalg.solve_triangular(L.T, y[:, None], upper=True)[:, 0]
        r = dict(S=.5 * float(W.square().sum()) + const + A0 - .5 * q2 + hl, half_logdet_P=hl, half_rho_Pinv_rho=.5 * q2, A0=A0, mean_b_norm2=float(mb.square().sum()),
                 kl_prior_readout=.5 * (trP - Nb) - hl + .5 * q2, L=L, mb=mb, rho=rho, P=P)
        if want_trinv:                                              # E_{b|W}[beta L] = const + A0 + rho.m + tr((P - I) P^-1)/2 + m^T (P - I) m / 2
            trinv = float(torch.linalg.solve_triangular(L, torch.eye(Nb, device=DEV), upper=False).square().sum())
            r['beta_loss'] = const + A0 - q2 + .5 * (Nb - trinv) + .5 * (q2 - r['mean_b_norm2'])
        return r
    pr.Tm, pr.ghat = Tm, ghat
    return pr, cond, const


def main(a):
    pr, cond, const = setup(a); n, m, D, D0, d = pr.n, pr.m, pr.D, pr.D0, pr.d; Nw, Nb = m * D0, m * d; t, sg = pr.t, pr.sigma
    out = dict(args=vars(a), loss='lnq, joint (W, A); Ansatz q(W) x exact regression conditional', n=n, Nw=Nw, Nb=Nb)
    # ---- check the algebra against the pipeline's own joint action at a random point
    torch.manual_seed(a.seed); W = torch.randn(m, D0, device=DEV); b = torch.randn(Nb, device=DEV); c = cond(W)
    x = torch.cat([W, b.view(m, d)], 1)[None]; U_pipe = float(pr.U(x)[0])
    U_here = .5 * float(W.square().sum()) + const + c['A0'] + float(c['rho'] @ b) + .5 * float(b @ (c['P'] @ b))
    out['check'] = dict(U_pipeline=U_pipe, U_regression_form=U_here, abs_diff=abs(U_pipe - U_here)); print('CHECK', json.dumps(out['check']), flush=True)
    assert abs(U_pipe - U_here) < 1e-6 * max(1., abs(U_pipe)), 'regression form does not reproduce the joint action'
    del c
    # ---- candidates for q(W)
    cands = {'prior': None}
    for spec in a.q:
        nm, path = spec.split('=', 1); g = torch.load(path, map_location=DEV, weights_only=False); Ls = g['Ls'].double(); assert Ls.shape[0] == Nw, (nm, Ls.shape)
        up = float(Ls.tril(-1).abs().max()) == 0. and float(Ls.triu(1).abs().max()) > 0.
        cands[nm] = dict(mu=g['mu'].double().reshape(-1), Ls=Ls, ld=float(g['logdet']), up=up)

    def nlq(g, X):                                                  # -log q up to the same dropped constant; X (S, Nw)
        if g is None:
            return .5 * X.square().sum(1)
        return .5 * torch.linalg.solve_triangular(g['Ls'], (X - g['mu']).T, upper=g['up']).T.square().sum(1) + g['ld']

    f = [json.load(open(f'{a.src}/temper_{k}/result.json'))['F_ais'] for k in ('fwd', 'rev')]; Fj = .5 * (f[0] + f[1])
    out['F'] = dict(fwd=f[0], rev=f[1], mean=Fj); res = out['q'] = {}

    def save():
        out['seconds'] = time.time() - T0; json.dump(out, open(a.out, 'w'), indent=1)
    # ---- truth side: chain samples, S at their W, conditional check, forward scores for every candidate
    rs = torch.load(f'{a.src}/ref/samples.pt'); B, Sn = rs.shape[:2]; keep = torch.arange(Sn // 4, Sn); per = max(1, a.fwd // B)
    pick = keep[torch.linspace(0, len(keep) - 1, per).round().long()]; Xp = rs[:, pick].reshape(-1, m, D).double().to(DEV); del rs
    Sp, xi2, blp, klr = [], [], [], []
    for j in range(len(Xp)):
        W = Xp[j, :, :D0]; bb = Xp[j, :, D0:].reshape(-1); c = cond(W, want_trinv=(j % 4 == 0)); Sp.append(c['S']); klr.append(c['kl_prior_readout'])
        xi2.append(float((c['L'].T @ (bb - c['mb'])).square().sum()) / Nb); blp.append(float(pr.U(Xp[j:j + 1])[0]) - .5 * float(Xp[j].square().sum())); del c
        if j % 8 == 7: print(f'[{time.time() - T0:6.0f}s] posterior sample {j + 1}/{len(Xp)}  S {Sp[-1]:.2f}  |xi|^2/Nb {xi2[-1]:.4f}', flush=True)
    Sp = torch.tensor(Sp, dtype=torch.float64, device=DEV); Wp = Xp[:, :, :D0].reshape(len(Xp), Nw)
    out['posterior'] = dict(samples=len(Xp), chains=B, per_chain=per, S=st(Sp), conditional_check_xi2_over_Nb=st(xi2), beta_loss=st(blp),
                            KL_p_prior=Fj - float(torch.tensor(blp).mean()), kl_prior_readout=st(klr),
                            readout_norm2_over_Nb=float(Xp[:, :, D0:].square().mean()), W_norm2_over_Nw=float(Wp.square().mean()))
    print('POSTERIOR', json.dumps(out['posterior']), flush=True); save()
    vps = {}
    for nm, g in cands.items():
        vp = Sp - nlq(g, Wp); vps[nm] = vp; res[nm] = dict(KL_p_q=dict(kl=Fj - float(vp.mean()), se=float(vp.view(B, -1).mean(1).std() / B ** .5), var=float(vp.var()), n=len(vp)))
    # ---- Ansatz side: draws from each q(W)
    for nm, g in cands.items():
        torch.manual_seed(a.seed + 1); z = torch.randn(a.K, Nw, device=DEV); Xq = z if g is None else g['mu'] + z @ g['Ls'].T
        S_, kr, bl_ = [], [], []
        for j in range(a.K):
            c = cond(Xq[j].view(m, D0), want_trinv=(j % 4 == 0)); S_.append(c['S']); kr.append(c['kl_prior_readout'])
            if 'beta_loss' in c: bl_.append(c['beta_loss'])
            del c
        v = torch.tensor(S_, dtype=torch.float64, device=DEV) - nlq(g, Xq)
        res[nm].update(KL_q_p=dict(kl=float(v.mean()) - Fj, se=float(v.std() / a.K ** .5), var=float(v.var()), n=a.K), G=float(v.mean()),
                       half_var_V=.5 * float(v.var()), kl_prior_readout=st(kr), beta_loss_under_ansatz=st(bl_),
                       KL_q_p_with_prior_readout=float(v.mean()) - Fj + float(torch.tensor(kr).mean()))
        fb = bar(v, vps[nm], B); res[nm].update(F_bar=fb, KL_q_p_bar=float(v.mean()) - fb['F'], KL_p_q_bar=fb['F'] - float(vps[nm].mean()))
        print(f'[{time.time() - T0:6.0f}s] SCORE {nm}', json.dumps(res[nm]), flush=True); save()
    pr_ = res['prior']
    for nm in res:
        if nm != 'prior':
            res[nm]['removed_vs_prior'] = dict(reverse=1 - res[nm]['KL_q_p']['kl'] / pr_['KL_q_p']['kl'], forward=1 - res[nm]['KL_p_q']['kl'] / pr_['KL_p_q']['kl'])
    save(); print('REGCOND_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True); ap.add_argument('--out', required=True); ap.add_argument('--q', action='append', default=[])
    ap.add_argument('--n', type=int, default=1024); ap.add_argument('--beta', type=float, default=300.); ap.add_argument('--gamma', type=float, default=1000.)
    ap.add_argument('--K', type=int, default=64); ap.add_argument('--fwd', type=int, default=64); ap.add_argument('--chunk', type=int, default=512); ap.add_argument('--seed', type=int, default=21)
    main(ap.parse_args())
