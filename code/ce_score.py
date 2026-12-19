"""Score the closed-form joint Ansatz  q(W, b) = q(W) x N(b; regression conditional of the quadratic twin)  against the TRUE cross-entropy
joint posterior. V_CE(W, b) = U_CE + log q = [S(W) + log q(W)] + D(W, b),  D = (beta / n) sum_n [CE_n - twin_n](W, b)  (the conditional's
terms cancel exactly against the twin part of U). Under q: G_CE = E_q V_CE >= F_CE and Var_q V_CE / 2 is the second-cumulant estimate of
KL(q || p_CE). With a CE truth directory (--ce: ref/ chains and temper_*/ from mf.py with TS_LOSS=ce, readout free) also both KLs.
Usage: ce_score.py --q name=<W gauss .pt> ... --out <json> --n --beta --gamma [--ce <dir>] [--K 128 --fwd 128]
"""
import argparse, json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regcond as RC
DEV = 'cuda'


def main(a):
    pr, cond, const = RC.setup(a); m, D, D0, d = pr.m, pr.D, pr.D0, pr.d; Nw, Nb = m * D0, m * d; t0 = time.time(); out = dict(args=vars(a), q={})

    @torch.no_grad()
    def gap(W, b):
        dr, _ = pr.drot(torch.cat([W, b.view(m, d)], 1)[None]); lt = pr.losses(dr, 'lnq')[0]; lc = pr.losses(dr, 'ce')[0]
        return pr.t * float((lc - lt).sum()), float(lc.mean()), float(lt.mean())
    cands = {}
    for spec in a.q:
        nm, path = spec.split('=', 1); g = torch.load(path, map_location=DEV, weights_only=False); Ls = g['Ls'].double()
        cands[nm] = dict(mu=g['mu'].double().reshape(-1), Ls=Ls, ld=float(g['logdet']), up=float(Ls.tril(-1).abs().max()) == 0. and float(Ls.triu(1).abs().max()) > 0.)
    nlq = lambda g, X: .5 * torch.linalg.solve_triangular(g['Ls'], (X - g['mu']).T, upper=g['up']).T.square().sum(1) + g['ld']
    Fce = None
    if a.ce:
        f = [json.load(open(f'{a.ce}/temper_{k}/result.json'))['F_ais'] for k in ('fwd', 'rev')]; Fce = .5 * (f[0] + f[1]); out['F_ce'] = dict(fwd=f[0], rev=f[1], mean=Fce)
        rs = torch.load(f'{a.ce}/ref/samples.pt'); B, Sn = rs.shape[:2]; keep = torch.arange(Sn // 4, Sn); per = max(1, a.fwd // B)
        Xp = rs[:, keep[torch.linspace(0, len(keep) - 1, per).round().long()]].reshape(-1, m, D).double().to(DEV); del rs; Sp, Dp, cep, xi2 = [], [], [], []
        for j in range(len(Xp)):
            W = Xp[j, :, :D0]; bb = Xp[j, :, D0:].reshape(-1); c = cond(W); dd, lc, lt = gap(W, bb); Sp.append(c['S']); Dp.append(dd); cep.append(lc)
            xi2.append(float((c['L'].T @ (bb - c['mb'])).square().sum()) / Nb); del c
        Sp = torch.tensor(Sp, device=DEV); Dp = torch.tensor(Dp, device=DEV); Wp = Xp[:, :, :D0].reshape(len(Xp), Nw)
        out['ce_posterior'] = dict(samples=len(Xp), chains=B, ce_mean=float(torch.tensor(cep).mean()), KL_p_prior=Fce - pr.n * pr.t * float(torch.tensor(cep).mean()),
                                   readout_xi2_over_Nb=float(torch.tensor(xi2).mean()), gap_mean=float(Dp.mean()), gap_sd=float(Dp.std()))
        print('CE POSTERIOR', json.dumps(out['ce_posterior']), flush=True)
    for nm, g in cands.items():
        torch.manual_seed(a.seed); z = torch.randn(a.K, Nw, device=DEV); X = g['mu'] + z @ g['Ls'].T; S, Dq, ce, tw = [], [], [], []
        for j in range(a.K):
            W = X[j].view(m, D0); c = cond(W); b = c['mb'] + torch.linalg.solve_triangular(c['L'].T, torch.randn(Nb, 1, device=DEV), upper=True)[:, 0]
            dd, lc, lt = gap(W, b); S.append(c['S']); Dq.append(dd); ce.append(lc); tw.append(lt); del c
        S = torch.tensor(S, device=DEV); Dq = torch.tensor(Dq, device=DEV); Vw = S - nlq(g, X); V = Vw + Dq
        r = dict(G_twin=float(Vw.mean()), G_ce=float(V.mean()), G_ce_se=float(V.std() / a.K ** .5), half_var_V_twin=.5 * float(Vw.var()), half_var_gap=.5 * float(Dq.var()),
                 half_var_V_ce=.5 * float(V.var()), gap_mean=float(Dq.mean()), ce_mean_under_q=float(torch.tensor(ce).mean()), twin_mean_under_q=float(torch.tensor(tw).mean()),
                 corr_Vtwin_gap=float(torch.corrcoef(torch.stack([Vw, Dq]))[0, 1]))
        if Fce is not None:
            vp = Sp - nlq(g, Wp) + Dp
            r.update(KL_q_p=dict(kl=float(V.mean()) - Fce, se=float(V.std() / a.K ** .5)), KL_p_q=dict(kl=Fce - float(vp.mean()), se=float(vp.view(B, -1).mean(1).std() / B ** .5), half_var=.5 * float(vp.var())))
        out['q'][nm] = r; print(f'[{time.time() - t0:5.0f}s] {nm}', json.dumps(r), flush=True); json.dump(out, open(a.out, 'w'), indent=1)
    print('CESCORE_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--q', action='append', default=[]); ap.add_argument('--ce', default=''); ap.add_argument('--n', type=int, default=1024)
    ap.add_argument('--beta', type=float, default=300.); ap.add_argument('--gamma', type=float, default=1000.); ap.add_argument('--K', type=int, default=128); ap.add_argument('--fwd', type=int, default=128)
    ap.add_argument('--chunk', type=int, default=512); ap.add_argument('--seed', type=int, default=61)
    main(ap.parse_args())
