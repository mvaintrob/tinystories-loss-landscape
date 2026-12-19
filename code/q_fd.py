"""NOTEBOOK 15.90: finite-data numbers for one plain-MSE cell (LayerNorm-free last block, joint (W, A)).
Per-context loss l_i of every posterior sample and of Ansatz / NNGP draws, on every context of an evaluation file (the cell's own contexts and, if the cell was built on a
subset, the rest as held-out contexts). From these:
  V        functional variance  sum_i Var(t l_i),  t = beta / n   (first order: beta x generalisation gap = V, free-energy shift = V / 2)
  loo      leave-one-out gap by importance weights exp(t l_i)
  sigma_F  first-order sample-to-sample s.d. of the free energy, (beta / sqrt n) x s.d. over contexts of E[l_i]
  held-out beta x (mean loss on the other contexts - mean loss on the cell's contexts)
  subsets  predicted free energy of a subset's posterior relative to this one, -log E exp(-beta (L_sub - L_train)), and its second-cumulant form
Usage: q_fd.py --out <prefix> --src <cell dir with ref/samples.pt> --q <W gauss> --n --beta --gamma [--eval_prep file] [--train_lo 0] [--K 256]
(env as for q_slices.py: TS_GAMMA, TS_BETA, TS_PREP, TS_LOSS=lnq, TS_ROOT, TS_CODE, TS_RECENTER). Writes <prefix>.json and <prefix>.pt."""
import argparse, json, math, os, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regcond as RC
DEV = 'cuda'; gelu = lambda v: F.gelu(v, approximate='tanh'); NB = 8


def corr(a, b):
    a = a.double().flatten(); b = b.double().flatten(); a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / (a.norm() * b.norm()).clamp(min=1e-300))


@torch.no_grad()
def main(a):
    pr, cond, const = RC.setup(a); m, D0, d = pr.m, pr.D0, pr.d; Nw, Nb = m * D0, m * d; sg = pr.sigma; n = pr.n; beta = pr.beta; t = beta / n; t0 = time.time(); T = lambda: f'[{time.time() - t0:6.0f}s]'; dt = pr.x.dtype
    Tm = pr.V.T @ (torch.eye(d, device=DEV, dtype=dt) - 1. / d) @ torch.diag(pr.lnp[0]); H = Tm @ pr.Mz[0] @ Tm.T
    assert float((pr.Mz[0] - pr.Mz[-1]).abs().max()) == 0 and float(pr.gz.abs().max()) == 0 and float(pr.base.abs().max()) == 0, 'plain MSE only: one curvature for every context, no linear term'
    dd = torch.load(a.eval_prep or os.environ['TS_PREP'], map_location='cpu', weights_only=True); x = dd['x'].to(DEV, dt); u = dd['u'].to(DEV, dt); Ne = len(x); a0 = pr.a
    assert float((a0 - dd['A'].to(DEV, dt) @ dd['V'].to(DEV, dt)).abs().max()) < 1e-12; del dd; phi0 = gelu(u); lo, hi = a.train_lo, a.train_lo + n
    assert hi <= Ne and float((x[lo:hi] - pr.x).abs().max()) == 0 and float((u[lo:hi] - pr.u).abs().max()) == 0, 'the cell\'s contexts are not rows train_lo.. of the evaluation file'
    tr = torch.zeros(Ne, dtype=torch.bool, device=DEV); tr[lo:hi] = True; n_out = Ne - n
    subs = {'rows_0_4096': (0, 4096), 'rows_0_16384': (0, 16384), 'rows_16384_32768': (16384, 32768), 'rows_32768_49152': (32768, 49152), 'all': (0, Ne)}
    subs = {k: v for k, v in subs.items() if v[1] <= Ne}
    out = dict(args=vars(a), dims=dict(m=m, D0=D0, d=d, n=n, n_eval=Ne, n_heldout=n_out), sigma=sg, beta=beta, t=t, mse_scale_c=float(H.diagonal().sum() / (d - 1))); arrays = dict(train=tr.cpu())

    def save():
        out['seconds'] = time.time() - t0; json.dump(out, open(a.out + '.json.tmp', 'w'), indent=1); os.replace(a.out + '.json.tmp', a.out + '.json'); torch.save(arrays, a.out + '.pt')

    def own(X):                                             # per-context loss of the network with whitened displacement X (m, D0 + d), all Ne contexts, float64
        phi = gelu(u + sg * x @ X[:, :D0].T); dr = (phi - phi0) @ a0 + sg * phi @ X[:, D0:]; return (.5 * ((dr @ H) * dr).sum(1)).double()

    class Group:
        def __init__(s): z = lambda: torch.zeros(NB, Ne, dtype=torch.float64, device=DEV); s.s1, s.s2, s.e0, s.e1, s.e2 = z(), z(), z(), z(), z(); s.cnt = [0] * NB; s.sub = []
        def add(s, l, b):
            w = (t * l).exp(); s.s1[b] += l; s.s2[b] += l * l; s.e0[b] += w; s.e1[b] += w * l; s.e2[b] += w * w; s.cnt[b] += 1
            s.sub.append([float(l[tr].mean())] + [float(l[v[0]:v[1]].mean()) for v in subs.values()])
        def summary(s, name):
            S = sum(s.cnt); cn = torch.tensor(s.cnt, dtype=torch.float64, device=DEV)[:, None]; mean = s.s1.sum(0) / S; var = (s.s2.sum(0) - S * mean ** 2) / (S - 1)
            mb = s.s1 / cn; vb = (s.s2 - cn * mb ** 2) / (cn - 1); Vb = (beta ** 2 / n) * vb[:, tr].mean(1)                               # per batch (chain): within-batch variance
            loo = s.e1.sum(0) / s.e0.sum(0); ess = (s.e0.sum(0) ** 2 / s.e2.sum(0) / S)[tr]; mt = mean[tr]
            r = dict(samples=S, batches=NB, L_in=float(mt.mean()), L_in_se_over_contexts=float(mt.std() / n ** .5), beta_L_in=float(beta * mt.mean()),
                     V=float((beta ** 2 / n) * var[tr].mean()), V_batch_mean=float(Vb.mean()), V_batch_se=float(Vb.std() / NB ** .5), V_batches=Vb.tolist(),
                     mean_var_per_context=float(var[tr].mean()), var_over_mean_sq=float(var[tr].mean() / (mt ** 2).mean()),
                     beta_gap_loo=float(beta * (loo[tr] - mt).mean()), loo_ess_share_quantiles_min_1pc_median=[float(ess.min()), float(ess.quantile(.01)), float(ess.median())],
                     sigma_F_first_order=float(beta * mt.std() / n ** .5), sd_over_contexts_of_mean_loss=float(mt.std()), top_1pc_contexts_share_of_V=float(var[tr].topk(max(n // 100, 1)).values.sum() / var[tr].sum()))
            if n_out:
                mo = mean[~tr]; se = float((mo.var() / n_out + mt.var() / n) ** .5)
                r.update(L_out=float(mo.mean()), beta_gap_heldout=float(beta * (mo.mean() - mt.mean())), beta_gap_heldout_se_context_sampling=beta * se, heldout_over_V=float(beta * (mo.mean() - mt.mean()) / r['V']))
            sb = torch.tensor(s.sub, dtype=torch.float64); r['beta2_var_of_L_in_over_samples'] = float(beta ** 2 * sb[:, 0].var()); r['dropped_correction_beta2_var_L_over_2n'] = r['beta2_var_of_L_in_over_samples'] / (2 * n); r['subsets'] = {}
            for j, (k, v) in enumerate(subs.items()):
                dl = beta * (sb[:, 1 + j] - sb[:, 0]); lw = -dl; fep = -(torch.logsumexp(lw, 0) - math.log(len(dl))); w = (lw - lw.max()).exp()
                r['subsets'][k] = dict(rows=list(v), mean=float(dl.mean()), var=float(dl.var()), second_cumulant=float(dl.mean() - dl.var() / 2), free_energy_perturbation=float(fep), fep_ess=float(w.sum() ** 2 / (w * w).sum()),
                                       sigma_first_order=float(beta * mean[v[0]:v[1]].std() / (v[1] - v[0]) ** .5))
            arrays[name + '_mean'] = mean.float().cpu(); arrays[name + '_var'] = var.float().cpu(); arrays[name + '_loo'] = loo.float().cpu(); arrays[name + '_sub'] = sb.float(); return r, mean, var

    # ---------------- posterior samples
    S = torch.load(a.src + '/ref/samples.pt', map_location='cpu', weights_only=False); C, Tk = S.shape[:2]; per = min(a.per_chain, Tk) if a.per_chain else Tk; idx = [int((i + 1) * Tk / per) - 1 for i in range(per)]; G = dict(post=Group())
    for c in range(C):
        Sc = S[c].to(DEV, dt)
        for i in idx: G['post'].add(own(Sc[i]), c % NB)
    del S, Sc; res = {}; res['post'], mp, vp = G['post'].summary('post'); print(T(), 'posterior: %d chains x %d' % (C, per), json.dumps(res['post']), flush=True); out['post'] = res['post']; save()
    # ---------------- Ansatz and NNGP draws
    g = torch.load(a.q, map_location=DEV, weights_only=False); Ls = g['Ls'].to(dt); mu = g['mu'].to(DEV, dt).reshape(-1); del g; gen = torch.Generator(device=DEV); gen.manual_seed(a.seed)
    rn = lambda *s: torch.randn(*s, device=DEV, dtype=dt, generator=gen); Wd = {'ansatz': mu + rn(a.K, Nw) @ Ls.T, 'nngp': rn(max(a.K // 4, NB * 2), Nw)}; del Ls; torch.cuda.empty_cache()
    for nm in ('ansatz', 'nngp'):
        G[nm] = Group()
        for j in range(len(Wd[nm])):
            W = Wd[nm][j].view(m, D0).contiguous(); r = cond(W); L = r['L']; b = r['mb'].view(m, d) + torch.linalg.solve_triangular(L.T, rn(Nb, 1), upper=True)[:, 0].view(m, d); del r, L
            G[nm].add(own(torch.cat([W, b], 1)), j % NB)
            if j % 32 == 31: print(T(), nm, 'draw %d/%d' % (j + 1, len(Wd[nm])), flush=True)
        res[nm], mq, vq = G[nm].summary(nm); out[nm] = res[nm]
        out[nm + '_vs_post'] = dict(V_ratio=res[nm]['V'] / res['post']['V'], corr_mean_loss_per_context=corr(mq[tr], mp[tr]), corr_var_per_context=corr(vq[tr], vp[tr]), corr_log_var_per_context=corr(vq[tr].clamp(min=1e-300).log(), vp[tr].clamp(min=1e-300).log()),
                                    L_in_diff=res[nm]['L_in'] - res['post']['L_in'])
        print(T(), nm, json.dumps(res[nm]), json.dumps(out[nm + '_vs_post']), flush=True); save()
    print('QFD_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--src', required=True); ap.add_argument('--q', required=True); ap.add_argument('--n', type=int, default=65498); ap.add_argument('--beta', type=float, required=True)
    ap.add_argument('--gamma', type=float, required=True); ap.add_argument('--K', type=int, default=256); ap.add_argument('--per_chain', type=int, default=0); ap.add_argument('--eval_prep', default=''); ap.add_argument('--train_lo', type=int, default=0)
    ap.add_argument('--chunk', type=int, default=512); ap.add_argument('--seed', type=int, default=90)
    main(ap.parse_args())
