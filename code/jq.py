"""Ansatz against a posterior on a different context set (the pool), without any free energy.
cecond.py --dump gives, for an Ansatz q built on the first n contexts (W Gaussian x readout conditional solved on those n contexts):
states drawn from q with V_n = U_n + log q at each, and V_n at a set of 'posterior' states (any sample set: HMC chains of the n-context
cell, or minibatch samples of the pool posterior). With D(z) = beta (L_pool(z) - L_n(z)), both mean losses over ALL their contexts,
V_pool = U_pool + log q = V_n + D, and for samples of a posterior p:
    J(q, p_n)    = KL(q||p_n) + KL(p_n||q)       = E_q[V_n]     - E_{p_n}[V_n]          (posterior states from p_n)
    J(q, p_pool) = KL(q||p_pool) + KL(p_pool||q) = E_q[V_n + D] - E_{p_pool}[V_n + D]   (posterior states from p_pool)
Both are exact identities (normalisers cancel). Check built in: beta L_n recomputed here on the posterior states against cecond's value.
Usage: jq.py --dump <pt> --out <json> --n --npool --beta --gamma --prep-n --prep-pool      (env TS_LOSS=ce TS_CODE)
"""
import argparse, json, os, sys, time
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import sgmc as SG
M = SG.M; DEV = 'cuda'


@torch.no_grad()
def both(PN, PP, Z, be, cb=8):
    """Z (S, m, D) -> beta L_n, beta L_pool (S,)."""
    a, b = [], []
    for lo in range(0, len(Z), cb):
        z = Z[lo:lo + cb].double().to(DEV); a.append(PN.full(z).cpu()); b.append(PP.full(z).cpu())
    return be * torch.cat(a), be * torch.cat(b)


def ms(v):
    """v (groups, k): mean and standard error from group means."""
    g = v.mean(1); return dict(mean=float(g.mean()), se=float(g.std() / len(g) ** .5))


def main(a):
    t0 = time.time(); M.PREP = Path(a.prep_pool); PP = SG.Pool(M.Problem(a.npool, a.beta, a.gamma)); M.PREP = Path(a.prep_n); PN = SG.Pool(M.Problem(a.n, a.beta, a.gamma))
    d = torch.load(a.dump, weights_only=False); be = a.beta; post = d['post']; B = post['chains']; Zp = post['Z']; m, D = Zp.shape[1:]
    Lnp, Lpp = both(PN, PP, Zp, be); Dp = (Lpp - Lnp).view(B, -1); chk = float((Lnp - be * post['ce'].double()).abs().max())
    out = dict(args=vars(a), check_beta_Ln_max_abs_diff=chk, posterior=dict(samples=len(Zp), chains=B, beta_L_n=ms(Lnp.view(B, -1)), beta_L_pool=ms(Lpp.view(B, -1)), D=ms(Dp)), q={})
    print(f'[{time.time() - t0:5.0f}s] posterior', json.dumps(out['posterior']), 'check', chk, flush=True)
    for nm, q in d['q'].items():
        K, nb = q['V'].shape; Lnq, Lpq = both(PN, PP, q['Z'].reshape(K * nb, m, D), be); Dq = (Lpq - Lnq).view(K, nb); Vq = q['V'].double(); vp = q['vp'].double().view(B, -1)
        eq, ep, eqd, epd = ms(Vq), ms(vp), ms(Vq + Dq), ms(vp + Dp)
        r = dict(K=K, nb=nb, beta_L_n_q=ms(Lnq.view(K, nb)), beta_L_pool_q=ms(Lpq.view(K, nb)), D_q=ms(Dq), E_q_Vn=eq, E_p_Vn=ep, E_q_Vpool=eqd, E_p_Vpool=epd,
                 J_n=dict(J=eq['mean'] - ep['mean'], se=(eq['se'] ** 2 + ep['se'] ** 2) ** .5), J_pool=dict(J=eqd['mean'] - epd['mean'], se=(eqd['se'] ** 2 + epd['se'] ** 2) ** .5))
        out['q'][nm] = r; print(f'[{time.time() - t0:5.0f}s] {nm}', json.dumps(r), flush=True); json.dump(out, open(a.out, 'w'), indent=1)
    json.dump(out, open(a.out, 'w'), indent=1); print('JQ_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dump', required=True); ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, required=True); ap.add_argument('--npool', type=int, required=True)
    ap.add_argument('--beta', type=float, required=True); ap.add_argument('--gamma', type=float, required=True); ap.add_argument('--prep-n', required=True); ap.add_argument('--prep-pool', required=True)
    main(ap.parse_args())
