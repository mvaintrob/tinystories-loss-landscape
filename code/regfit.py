"""Fit q(W) = N(mu, block-diagonal over neurons) by reverse KL to the readout-integrated (collapsed) target of regcond.py.
Chain-free: starts from the prior and never sees posterior samples.

Stationarity of KL(q || p_W) for a Gaussian:  E_q grad S = 0,   Lambda = E_q hess S   (here restricted to per-neuron blocks).
  gradient   grad S(W) = E_{b | W}[grad_W U(W, b)]   (Fisher identity), one exact conditional draw of b per W draw;
  curvature  E_q[hess S]_kk = I + E_q[g_data,k (W - mu)_k^T] Lambda_k   (Price / Stein; the prior part is taken exactly);
  iteration  Lambda_k <- (1 - eta) Lambda_k + eta sym(.),   mu_k <- mu_k - eta Lambda_k^-1 E_q[g_k],   eta = eta0 / (1 + k / decay),
with antithetic pairs W = mu +- Lambda^-1/2 z. G = E_q[S + log q] is tracked on the same draws (upper bound on F).
Writes gauss_gvi.pt (mu, Ls, logdet) in the usual format, W only, so regcond.py --q can score it.
Usage: regfit.py --out <dir> --n --beta --gamma [--iters 80 --K 64 --eta 0.3 --decay 20]
"""
import argparse, json, os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regcond as RC
M = RC.M; DEV = 'cuda'


def main(a):
    pr, cond, const = RC.setup(a); m, D0, d = pr.m, pr.D0, pr.d; Nw = m * D0; os.makedirs(a.out, exist_ok=True)
    mu = torch.zeros(m, D0, device=DEV); Lam = torch.eye(D0, device=DEV).repeat(m, 1, 1); hist = []; t0 = time.time(); torch.manual_seed(a.seed)
    for k in range(1, a.iters + 1):
        eta = a.eta / (1 + k / a.decay); R = torch.linalg.cholesky(Lam)                                   # Lam_k = R R^T
        z = torch.randn(a.K // 2, m, D0, device=DEV); z = torch.cat([z, -z])
        dW = torch.linalg.solve_triangular(R.transpose(1, 2)[None], z[..., None], upper=True)[..., 0]     # R^-T z: covariance Lam^-1
        gs, Ss = [], []
        for i in range(a.K):
            W = mu + dW[i]; c = cond(W); Ss.append(c['S'])
            b = c['mb'] + torch.linalg.solve_triangular(c['L'].T, torch.randn(m * d, 1, device=DEV), upper=True)[:, 0]; del c
            x = torch.cat([W, b.view(m, d)], 1)[None].requires_grad_(True)
            gs.append(torch.autograd.grad(pr.U(x)[0], x)[0][0, :, :D0] - W)                               # data part of grad_W U at an exact conditional draw
        gd = torch.stack(gs); S = torch.tensor(Ss, dtype=torch.float64, device=DEV)
        ld = -float(R.diagonal(dim1=1, dim2=2).log().sum()); G = float((S - .5 * z.square().sum((1, 2))).mean()) - ld
        g = gd.mean(0) + mu                                                                               # E grad S (E[W] = mu exactly with antithetic pairs)
        Hd = torch.einsum('bki,bkj->kij', gd, dW) / a.K @ Lam; Hn = torch.eye(D0, device=DEV) + .5 * (Hd + Hd.transpose(1, 2))
        Lam_new = (1 - eta) * Lam + eta * Hn; ev, Q = torch.linalg.eigh(Lam_new); floor = int((ev < a.floor).sum())
        Lam_new = (Q * ev.clamp_min(a.floor)[:, None, :]) @ Q.transpose(1, 2)
        step = torch.linalg.solve(Lam_new, g[..., None])[..., 0]; dec = float((g * step).sum())
        if dec > a.clip: step = step * (a.clip / dec) ** .5
        row = dict(k=k, eta=eta, G=G, G_se=float((S - .5 * z.square().sum((1, 2))).std() / a.K ** .5), decrement=dec, mean_norm=float(mu.norm()),
                   dLam_rel=float((Hn - Lam).norm() / Lam.norm()), floored=floor, half_logdet_Lam=-ld, seconds=time.time() - t0)
        hist.append(row); print(json.dumps(row), flush=True); Lam = Lam_new; mu = mu - eta * step
        if k % 10 == 0 or k == a.iters:
            R = torch.linalg.cholesky(Lam); Rit = torch.linalg.inv(R).transpose(1, 2)                      # block factor of the covariance: W = mu + R^-T z
            torch.save(dict(mu=mu.reshape(-1).cpu(), Ls=torch.block_diag(*Rit).cpu(), logdet=-float(R.diagonal(dim1=1, dim2=2).log().sum()),
                            blocks=Lam.cpu(), args=vars(a), iters=k), f'{a.out}/gauss_gvi.pt')
            json.dump(hist, open(f'{a.out}/history.json', 'w'))
    print('REGFIT_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=1024); ap.add_argument('--beta', type=float, default=300.); ap.add_argument('--gamma', type=float, default=1000.)
    ap.add_argument('--iters', type=int, default=80); ap.add_argument('--K', type=int, default=64); ap.add_argument('--eta', type=float, default=.3); ap.add_argument('--decay', type=float, default=20.)
    ap.add_argument('--clip', type=float, default=50.); ap.add_argument('--floor', type=float, default=.05); ap.add_argument('--chunk', type=int, default=512); ap.add_argument('--seed', type=int, default=31)
    main(ap.parse_args())
