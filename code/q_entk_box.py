"""eNTK Gaussians on W for a quadratic-loss cell (klq / mse fields via TS_RECENTER), in the gauss_gvi.pt format. NOTEBOOK 15.79 (18 Dec 2026).
  entk     : mu = 0,                 Lam = U_WW - U_Wb U_bb^-1 U_bW at the trained weights (W-marginal of the joint Gauss-Newton / Laplace Gaussian)
  entk_m1  : mu = -Lam^-1 grad S(0), same Lam          (one Newton step of the exact W-marginal S from the trained weights)
  lapm     : mu = 0,                 Lam = hess S(0)    (exact Hessian of the W-marginal at the trained weights; skipped if not positive definite)
  lapm_m1  : mu = -hess S(0)^-1 grad S(0)
  entk_mfit: eNTK covariance, mean iterated to E_q grad S = 0 (--miters, K antithetic draws per iteration)
Usage: q_entk_box.py --out <cell dir> --n --beta --gamma [--miters 8]      (env as for regdense_ef.py)"""
import argparse, json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regdense_ef as RD
DEV = 'cuda'; T0 = time.time(); log = lambda *a: print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)


def save(a, tag, mu, Lam, **extra):
    R = torch.linalg.cholesky(Lam); Ls = torch.linalg.solve_triangular(R.T, torch.eye(len(Lam), device=DEV, dtype=Lam.dtype), upper=True); ld = -float(R.diagonal().log().sum())
    os.makedirs(f'{a.out}/{tag}', exist_ok=True); torch.save(dict(mu=mu.cpu(), Ls=Ls.cpu(), logdet=ld, args=vars(a), kind=tag, **extra), f'{a.out}/{tag}/gauss_gvi.pt'); log('SAVED', tag, 'half log det cov', round(ld, 3), '|mu|', round(float(mu.norm()), 3)); return R, ld


def main(a):
    Dn = RD.Dense(a); pr = Dn.pr; m, D0, d, Nw = Dn.m, Dn.D0, Dn.d, Dn.Nw; info = dict(args=vars(a)); torch.manual_seed(a.seed)
    with torch.no_grad():
        W0 = torch.zeros(m, D0, device=DEV, dtype=pr.a.dtype); c = Dn.cond(W0); phi, p1, p2 = Dn.derivs(W0); r, s = Dn.rs(phi, pr.a)
        info['at_trained'] = dict(readout_mean_norm=float(c['mb'].norm()), r_abs_max=float(r.abs().max()), s_abs_max=float(s.abs().max()), S=float(c['S'])); log('trained weights', json.dumps(info['at_trained']))
        H = Dn.uww(p1, p2, pr.a, s); H = .5 * (H + H.T); info['frozen_readout_half_logdet_cov'] = -float(torch.linalg.cholesky(H).diagonal().log().sum())
        J = Dn.uwb(phi, p1, pr.a, r); Y = torch.linalg.solve_triangular(c['L'], J.T, upper=False); del J; LamE = H - Y.T @ Y; del Y, H; LamE = .5 * (LamE + LamE.T)
        ev = torch.linalg.eigvalsh(LamE); info['entk_precision_eigs'] = dict(min=float(ev.min()), max=float(ev.max()), below_1=int((ev < 1 - 1e-9).sum())); log('eNTK precision eigenvalues', json.dumps(info['entk_precision_eigs']), '| frozen-readout half log det cov', info['frozen_readout_half_logdet_cov'])
        z0 = torch.zeros(Nw, device=DEV, dtype=LamE.dtype); RE, ld = save(a, 'entk', z0, LamE); info['entk_half_logdet_cov'] = ld
        blk = torch.stack([torch.cholesky_inverse(RE)[j * D0:(j + 1) * D0, j * D0:(j + 1) * D0] for j in range(0, m, 37)]) if False else None
        gS = Dn.grad_S(W0, c, a.nbm); st = {}; Hs, g2 = Dn.hess_S(W0, c, st); Hs = .5 * (Hs + Hs.T); info['grad_S0'] = dict(norm=float(gS.norm()), norm_second_estimate=float(g2.norm()), diff=float((gS - g2).norm()), newton_decrement_entk=float(gS @ torch.cholesky_solve(gS[:, None], RE)[:, 0])); info['hess_pieces'] = st
        mu1 = -torch.cholesky_solve(gS[:, None], RE)[:, 0]; save(a, 'entk_m1', mu1, LamE); info['entk_m1_mean_norm'] = float(mu1.norm()); log('grad S at the trained weights', json.dumps(info['grad_S0']))
        Rl, inf_ = torch.linalg.cholesky_ex(Hs); evs = torch.linalg.eigvalsh(Hs); info['lapm_precision_eigs'] = dict(min=float(evs.min()), max=float(evs.max()), below_1=int((evs < 1 - 1e-9).sum()), rel_diff_from_entk=float((Hs - LamE).norm() / (LamE - torch.eye(Nw, device=DEV)).norm())); log('marginal-Laplace precision', json.dumps(info['lapm_precision_eigs']))
        if int(inf_) == 0:
            _, ldl = save(a, 'lapm', z0, Hs); info['lapm_half_logdet_cov'] = ldl; mul = -torch.cholesky_solve(gS[:, None], Rl)[:, 0]; save(a, 'lapm_m1', mul, Hs); info['lapm_m1_mean_norm'] = float(mul.norm()); info['cos_m1_means'] = float(mul @ mu1 / mul.norm() / mu1.norm())
        del Hs, Rl; json.dump(info, open(f'{a.out}/entk_info.json', 'w'), indent=1)
        mu = mu1.clone(); hist = []; h = a.K // 2
        for k in range(1, a.miters + 1):
            z = torch.randn(h, Nw, device=DEV, dtype=LamE.dtype); z = torch.stack([z, -z], 1).reshape(a.K, Nw); X = mu + torch.linalg.solve_triangular(RE.T, z.T, upper=True).T; gs, S = [], []
            for i in range(a.K): W = X[i].view(m, D0); ci = Dn.cond(W); S.append(ci['S']); gs.append(Dn.grad_S(W, ci, a.nb)); del ci
            gbar = torch.stack(gs).mean(0); step = torch.cholesky_solve(gbar[:, None], RE)[:, 0]; dec = float(gbar @ step); Vq = torch.tensor(S, device=DEV) - .5 * z.square().sum(1); G = float(Vq.mean()) - ld
            row = dict(k=k, G=G, G_se=float(Vq.view(h, 2).mean(1).std() / h ** .5), half_var_V=.5 * float(Vq.var()), decrement=dec, mean_norm=float(mu.norm()), seconds=time.time() - T0); hist.append(row); log('MFIT', json.dumps(row))
            if dec > a.clip: step = step * (a.clip / dec) ** .5
            mu = mu - a.eta * step; info['mfit'] = hist; json.dump(info, open(f'{a.out}/entk_info.json', 'w'), indent=1)
        if a.miters: save(a, 'entk_mfit', mu, LamE, iters=a.miters); info['entk_mfit_mean_norm'] = float(mu.norm()); info['cos_mfit_m1'] = float(mu @ mu1 / mu.norm() / mu1.norm()); json.dump(info, open(f'{a.out}/entk_info.json', 'w'), indent=1)
    print('QENTK_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=1024); ap.add_argument('--beta', type=float, default=300.); ap.add_argument('--gamma', type=float, default=1000.)
    ap.add_argument('--K', type=int, default=32); ap.add_argument('--nb', type=int, default=8); ap.add_argument('--nbm', type=int, default=512); ap.add_argument('--nq', type=int, default=512); ap.add_argument('--eta', type=float, default=.7); ap.add_argument('--clip', type=float, default=400.)
    ap.add_argument('--miters', type=int, default=8); ap.add_argument('--chunk', type=int, default=512); ap.add_argument('--nc', type=int, default=256); ap.add_argument('--seed', type=int, default=81); ap.add_argument('--floor', type=float, default=.05)
    main(ap.parse_args())
