"""NOTEBOOK 15.89: three observables for one plain-MSE cell (LayerNorm-free last block, joint (W, A)).
  1. function: posterior samples against draws of the Ansatz, the per-neuron-block Ansatz and the NNGP, as networks (true cross-entropy, KL from the trained model, own loss,
     block-output change, gates), compared per context and per neuron;
  2. information per neuron (KL of the neuron's marginal from the prior, incoming side exact, readout side from draws) against the neuron's importance (mean-ablation);
  3. coupling between neurons: pairwise mutual information of the incoming blocks under the fitted Gaussian, against functional overlaps of the trained neurons.
Usage: q_obs.py --out <prefix> --src <cell dir with ref/samples.pt> --q <dense W gauss> [--qb <block W gauss>] --n --beta --gamma [--K 64] [--ne 16384]
(env as for q_slices.py: TS_GAMMA, TS_BETA, TS_PREP, TS_LOSS=lnq, TS_ROOT, TS_CODE, TS_RECENTER). Writes <prefix>.json (summary) and <prefix>.pt (arrays for pictures)."""
import argparse, json, os, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import regcond as RC
DEV = 'cuda'; gelu = lambda v: F.gelu(v, approximate='tanh')


def corr(a, b):
    a = a.double().flatten(); b = b.double().flatten(); a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / (a.norm() * b.norm()).clamp(min=1e-300))


def spearman(a, b): return corr(a.flatten().argsort().argsort(), b.flatten().argsort().argsort())


@torch.no_grad()
def main(a):
    pr, cond, const = RC.setup(a); m, D0, d = pr.m, pr.D0, pr.d; Nw, Nb = m * D0, m * d; sg = pr.sigma; ne = a.ne; t0 = time.time(); T = lambda: f'[{time.time() - t0:6.0f}s]'; dt = pr.x.dtype; ar = torch.arange(m, device=DEV)
    out = dict(args=vars(a), dims=dict(m=m, D0=D0, d=d, n=pr.n, ne=ne), sigma=sg, beta=pr.beta); arrays = {}

    def save():
        out['seconds'] = time.time() - t0; json.dump(out, open(a.out + '.json.tmp', 'w'), indent=1); os.replace(a.out + '.json.tmp', a.out + '.json'); torch.save(arrays, a.out + '.pt')
    dd = torch.load(os.environ['TS_PREP'], map_location='cpu', weights_only=True)
    h = dd['h'][:ne].to(DEV, dt); y = dd['y'][:ne].to(DEV).long(); V = dd['V'].to(DEV, dt); Um = dd['unembed'].to(DEV, dt); lw = dd['ln_weight'].to(DEV, dt); lb = dd['ln_bias'].to(DEV, dt)
    a0 = pr.a; out['readout_check_max_abs_diff'] = float((a0 - dd['A'].to(DEV, dt) @ V).abs().max()); del dd
    x = pr.x[:ne]; u = pr.u[:ne]; phi0 = gelu(u); Tm = pr.V.T @ (torch.eye(d, device=DEV, dtype=dt) - 1. / d) @ torch.diag(pr.lnp[0]); ghat = (pr.gz @ Tm.T)[:ne]

    def logits(dr): z = h + dr @ V.T; return (z - z.mean(-1, keepdim=True)) * lw + lb
    z0 = logits(torch.zeros(ne, d, device=DEV, dtype=dt)); LP0 = torch.cat([(z0[lo:lo + 2048] @ Um).log_softmax(-1).float() for lo in range(0, ne, 2048)]); ce0 = -LP0.gather(1, y[:, None])[:, 0].to(dt); top0 = LP0.argmax(1)

    def ev(dr):          # per-context true cross-entropy, KL(trained || net), top-token agreement, the model's own quadratic loss
        z = logits(dr); ce, kl, ag, own = [], [], [], []
        for lo in range(0, ne, 2048):
            lp = (z[lo:lo + 2048] @ Um).log_softmax(-1); l0 = LP0[lo:lo + 2048].to(dt); ce.append(-lp.gather(1, y[lo:lo + 2048, None])[:, 0]); kl.append((l0.exp() * (l0 - lp)).sum(1)); ag.append(lp.argmax(1) == top0[lo:lo + 2048])
            ee = dr[lo:lo + 2048]; Hh = Tm @ pr.Mz[lo:lo + 2048] @ Tm.T; own.append((ghat[lo:lo + 2048] * ee).sum(1) + .5 * (ee * torch.einsum('nij,nj->ni', Hh, ee)).sum(1))
        return torch.cat(ce), torch.cat(kl), torch.cat(ag).to(dt), torch.cat(own)

    def net(X):
        pre = u + sg * x @ X[:, :D0].T; phi = gelu(pre); dr = (phi - phi0) @ a0 + sg * phi @ X[:, D0:]; ce, kl, ag, own = ev(dr)
        return dict(ce=ce, kl=kl, ag=ag, own=own, dr=dr, dr2=dr.square().sum(1), gate=(pre > 0).to(dt).mean(0), act=phi.mean(0))
    base = net(torch.zeros(m, D0 + d, device=DEV, dtype=dt)); gate0, act0 = base['gate'], base['act']
    out['trained'] = dict(ce=float(ce0.mean()), own=float(base['own'].mean()), gate_open_share_mean=float(gate0.mean()))
    KEYS = ('ce', 'kl', 'ag', 'own', 'dr', 'dr2', 'gate', 'act')

    class Group:
        def __init__(s): s.sum = [dict(), dict()]; s.n = [0, 0]; s.scal = [[], []]
        def add(s, r, half):
            for k in KEYS: s.sum[half][k] = r[k].clone() if k not in s.sum[half] else s.sum[half][k] + r[k]
            s.n[half] += 1; s.scal[half].append([float(r['ce'].mean()), float(r['kl'].mean()), float(r['own'].mean()), float(r['ag'].mean()), float(r['dr2'].mean())])
        def view(s, halves=(0, 1)):
            n = sum(s.n[i] for i in halves); mean = {k: sum(s.sum[i][k] for i in halves) / n for k in KEYS}
            return dict(dce=mean['ce'] - ce0, kl=mean['kl'], own=mean['own'], drm=mean['dr'], var=mean['dr2'] - mean['dr'].square().sum(1), msq=mean['dr2'], dgate=mean['gate'] - gate0, dact=mean['act'] - act0)
        def scalars(s):
            v = torch.tensor(s.scal[0] + s.scal[1], dtype=torch.float64); nm = ('ce', 'kl_trained_net', 'own_loss', 'top_token_agreement', 'output_change_sq'); r = {k: float(v[:, i].mean()) for i, k in enumerate(nm)}
            r.update({k + '_sd_over_networks': float(v[:, i].std()) for i, k in enumerate(nm)}); r['n'] = len(v); r['ce_half_means'] = [float(torch.tensor(s.scal[i])[:, 0].mean()) for i in (0, 1)]; return r

    def cmp(A, B):
        r = {k: corr(A[k], B[k]) for k in ('dce', 'kl', 'own', 'var', 'msq', 'dgate', 'dact')}; r['drm_cos'] = float((A['drm'] * B['drm']).sum() / (A['drm'].norm() * B['drm'].norm())); r['drm_rel_err'] = float((A['drm'] - B['drm']).norm() / B['drm'].norm())
        r['var_level_ratio'] = float(A['var'].mean() / B['var'].mean()); r['dce_mean_diff'] = float(A['dce'].mean() - B['dce'].mean()); return r

    # ---------------- 1. function
    S = torch.load(a.src + '/ref/samples.pt', map_location='cpu', weights_only=False); C, Tk = S.shape[:2]; per = a.K // C; idx = [int((i + 1) * Tk / per) - 1 for i in range(per)]; G = dict(post=Group())
    for c in range(C):
        for i in idx: G['post'].add(net(S[c, i].to(DEV, dt)), 0 if c < C // 2 else 1)
    print(T(), 'posterior samples done: %d chains x %d' % (C, per), G['post'].scalars(), flush=True)
    g = torch.load(a.q, map_location=DEV, weights_only=False); Ls = g['Ls'].to(dt); mu = g['mu'].to(DEV, dt).reshape(-1); del g; gen = torch.Generator(device=DEV); gen.manual_seed(a.seed)
    rn = lambda *s: torch.randn(*s, device=DEV, dtype=dt, generator=gen); Wd = {'ansatz': mu + rn(a.K, Nw) @ Ls.T, 'nngp': rn(a.K, Nw)}
    if a.qb: g = torch.load(a.qb, map_location=DEV, weights_only=False); Wd['block'] = g['mu'].to(DEV, dt).reshape(-1) + rn(a.K, Nw) @ g['Ls'].to(dt).T; del g
    torch.cuda.empty_cache(); Cb = torch.zeros(m, d, d, device=DEV, dtype=dt); mbs = []
    for nm in ('ansatz', 'block', 'nngp'):
        if nm not in Wd: continue
        G[nm] = Group()
        for j in range(a.K):
            W = Wd[nm][j].view(m, D0).contiguous(); r = cond(W); L = r['L']; mb = r['mb'].view(m, d); b = mb + torch.linalg.solve_triangular(L.T, rn(Nb, 1), upper=True)[:, 0].view(m, d); del r
            if nm == 'ansatz': Cv = torch.cholesky_inverse(L); Cb += Cv.view(m, d, m, d)[ar, :, ar, :]; mbs.append(mb.clone()); del Cv
            del L; G[nm].add(net(torch.cat([W, b], 1)), j % 2)
            if j % 16 == 15: print(T(), nm, 'draw %d/%d' % (j + 1, a.K), flush=True)
        print(T(), nm, G[nm].scalars(), flush=True)
    out['function'] = dict(scalars={k: G[k].scalars() for k in G}, ceiling_post_half_vs_half=cmp(G['post'].view((0,)), G['post'].view((1,))))
    for nm in G:
        if nm == 'post': continue
        out['function'][nm] = dict(full_vs_post_full=cmp(G[nm].view(), G['post'].view()), half_vs_post_other_half=cmp(G[nm].view((0,)), G['post'].view((1,))), own_half_vs_half=cmp(G[nm].view((0,)), G[nm].view((1,))))
        print(T(), nm, 'vs posterior, half against half:', {k: round(v, 3) for k, v in out['function'][nm]['half_vs_post_other_half'].items()}, flush=True)
    print(T(), 'ceiling:', {k: round(v, 3) for k, v in out['function']['ceiling_post_half_vs_half'].items()}, flush=True)
    for nm in G:
        v = G[nm].view(); arrays[f'fn_{nm}'] = {k: v[k].float().cpu() for k in ('dce', 'kl', 'own', 'var', 'dgate', 'dact')}
        for hh in (0, 1): arrays[f'fn_{nm}_h{hh}'] = {k: G[nm].view((hh,))[k].float().cpu() for k in ('dce', 'var', 'dgate')}
    arrays['ce0'] = ce0.float().cpu(); arrays['y'] = y.cpu(); save(); del Wd, G; torch.cuda.empty_cache()

    # ---------------- 2. information per neuron
    Sig = Ls @ Ls.T; Sig = .5 * (Sig + Sig.T); del Ls; S4 = Sig.view(m, D0, m, D0); Sb = S4[ar, :, ar, :].clone(); muW = mu.view(m, D0); ldj = torch.linalg.slogdet(Sb)[1]
    kin_mean = .5 * muW.square().sum(1); kin_cov = .5 * (Sb.diagonal(dim1=1, dim2=2).sum(1) - D0 - ldj); mbs = torch.stack(mbs); K = len(mbs); mbm = mbs.mean(0); dm = mbs - mbm; Cmb = torch.einsum('kji,kjl->jil', dm, dm) / (K - 1); Cc = Cb / K
    kl_cov = lambda M: .5 * (M.diagonal(dim1=1, dim2=2).sum(1) - d - torch.linalg.slogdet(M)[1]); kout_mean = .5 * mbm.square().sum(1); kout_cov = kl_cov(Cc + Cmb); kout_cov_cond = kl_cov(Cc)
    imp_ce = torch.zeros(m, device=DEV, dtype=dt); imp_own = torch.zeros(m, device=DEV, dtype=dt)
    for j in range(m): ce, kl, ag, own = ev(-(phi0[:, j] - phi0[:, j].mean())[:, None] * a0[j][None, :]); imp_ce[j] = (ce - ce0).mean(); imp_own[j] = own.mean()
    Sf = S.reshape(C * Tk, m, D0 + d).to(DEV, dt); pm = Sf.mean(0); pv = Sf.var(0); del Sf
    info = dict(kin_mean=kin_mean, kin_cov=kin_cov, kin=kin_mean + kin_cov, kout_mean=kout_mean, kout_cov=kout_cov, kout=kout_mean + kout_cov, ktot=kin_mean + kin_cov + kout_mean + kout_cov, kout_cov_cond_only=kout_cov_cond)
    imp = dict(own_loss_rise=imp_own, ce_rise=imp_ce, readout_norm=a0.norm(dim=1), activation_sd=phi0.std(0), gate_open_share=gate0)
    chk = dict(in_mean_sq=corr(pm[:, :D0].square().sum(1), muW.square().sum(1)), in_var_trace=corr(pv[:, :D0].sum(1), Sb.diagonal(dim1=1, dim2=2).sum(1)), out_mean_sq=corr(pm[:, D0:].square().sum(1), mbm.square().sum(1)),
               out_var_trace=corr(pv[:, D0:].sum(1), (Cc + Cmb).diagonal(dim1=1, dim2=2).sum(1)), in_mean_cos=float((pm[:, :D0] * muW).sum() / (pm[:, :D0].norm() * muW.norm())), out_mean_cos=float((pm[:, D0:] * mbm).sum() / (pm[:, D0:].norm() * mbm.norm())),
               in_var_trace_ratio=float(Sb.diagonal(dim1=1, dim2=2).sum() / pv[:, :D0].sum()), out_var_trace_ratio=float((Cc + Cmb).diagonal(dim1=1, dim2=2).sum() / pv[:, D0:].sum()))
    top = lambda v, q: float(v.sort(descending=True).values[:max(1, int(q * len(v)))].sum() / v.sum())
    out['info'] = dict(sums={k: float(v.sum()) for k, v in info.items()}, per_neuron_quantiles={k: [float(v.quantile(q)) for q in (0., .1, .5, .9, 1.)] for k, v in info.items()}, top10pct_share={k: top(v, .1) for k, v in info.items()},
                       spearman={ki: {kj: spearman(vi, vj) for kj, vj in imp.items()} for ki, vi in info.items()}, importance_sums=dict(own_loss_rise=float(imp_own.sum()), ce_rise=float(imp_ce.sum()), beta_times_own_loss_rise_quantiles=[float(pr.beta * imp_own.quantile(q)) for q in (0., .1, .5, .9, 1.)]),
                       ansatz_vs_chains_per_neuron=chk, half_logdet_W=.5 * float(torch.linalg.slogdet(Sig)[1]), multi_information_W=.5 * float(ldj.sum() - torch.linalg.slogdet(Sig)[1]))
    arrays['info'] = {k: v.float().cpu() for k, v in info.items()}; arrays['imp'] = {k: v.float().cpu() for k, v in imp.items()}; print(T(), 'information per neuron:', out['info']['sums'], out['info']['spearman']['kin'], chk, flush=True); save()

    # ---------------- 3. coupling between neurons
    iu = torch.triu_indices(m, m, 1, device=DEV)

    def pair_mi(M4, Mb, ld):          # 0.5 * (logdet M_jj + logdet M_kk - logdet M_[jk][jk]); for a covariance this is the mutual information, for a precision the conditional one
        o = torch.zeros(m, m, device=DEV, dtype=dt)
        for lo in range(0, iu.shape[1], 2048):
            J, K_ = iu[0, lo:lo + 2048], iu[1, lo:lo + 2048]; X = M4[J, :, K_, :]; M = torch.cat([torch.cat([Mb[J], X], 2), torch.cat([X.transpose(1, 2), Mb[K_]], 2)], 1); v = .5 * (ld[J] + ld[K_] - torch.linalg.slogdet(M)[1]); o[J, K_] = v; o[K_, J] = v
        return o
    mi = pair_mi(S4, Sb, ldj); Pw = torch.cholesky_inverse(torch.linalg.cholesky(Sig)); Pw = .5 * (Pw + Pw.T); P4 = Pw.view(m, D0, m, D0); Pb = P4[ar, :, ar, :].clone(); cmi = pair_mi(P4, Pb, torch.linalg.slogdet(Pb)[1]); del Pw, P4, Sig, S4; torch.cuda.empty_cache()
    actc = torch.corrcoef(phi0.T); Hbar = torch.zeros(d, d, device=DEV, dtype=dt)
    for lo in range(0, ne, 2048): Hbar += (Tm @ pr.Mz[lo:lo + 2048] @ Tm.T).sum(0)
    Hbar /= ne; R = a0 @ Hbar @ a0.T; rc = R / (R.diagonal().sqrt()[:, None] * R.diagonal().sqrt()[None, :]); w0 = torch.linalg.lstsq(pr.x, pr.u).solution.T; wn = w0 / w0.norm(dim=1, keepdim=True); wc = wn @ wn.T
    with torch.enable_grad(): uu = u.clone().requires_grad_(True); gelu(uu).sum().backward(); dphi = uu.grad.detach()
    Gn = torch.zeros(Nw, Nw, device=DEV, dtype=dt)
    for lo in range(0, ne, 1024): Z = (dphi[lo:lo + 1024, :, None] * x[lo:lo + 1024, None, :]).reshape(-1, Nw); Gn.addmm_(Z.T, Z)
    gn = (Gn.view(m, D0, m, D0).square().sum((1, 3)).sqrt() / ne) * R.abs(); del Gn; torch.cuda.empty_cache()
    v = mi[iu[0], iu[1]]; vc = cmi[iu[0], iu[1]]; ov = dict(abs_activation_corr=actc.abs(), abs_readout_overlap=rc.abs(), abs_incoming_cos=wc.abs(), act_times_readout=(actc * rc).abs(), gauss_newton_block=gn); srt = v.sort(descending=True)
    cp = dict(pairs=int(len(v)), sum_pairwise_mi=float(v.sum()), sum_pairwise_cmi=float(vc.sum()), mi_quantiles=[float(v.quantile(q)) for q in (.5, .9, .99, .999, 1.)], cmi_quantiles=[float(vc.quantile(q)) for q in (.5, .9, .99, .999, 1.)],
              top1pct_share_mi=top(v, .01), top10pct_share_mi=top(v, .1), top1pct_share_cmi=top(vc, .01), spearman_mi={k: spearman(v, o[iu[0], iu[1]]) for k, o in ov.items()}, spearman_cmi={k: spearman(vc, o[iu[0], iu[1]]) for k, o in ov.items()},
              spearman_mi_cmi=spearman(v, vc), degree_spearman=dict(kin=spearman(mi.sum(1), info['kin']), own_loss_rise=spearman(mi.sum(1), imp_own), ce_rise=spearman(mi.sum(1), imp_ce), gate_open_share=spearman(mi.sum(1), gate0)), top_pairs=[])
    for r_ in srt.indices[:30].tolist():
        j, k = int(iu[0, r_]), int(iu[1, r_]); cp['top_pairs'].append(dict(j=j, k=k, mi=float(mi[j, k]), cmi=float(cmi[j, k]), activation_corr=float(actc[j, k]), readout_overlap=float(rc[j, k]), incoming_cos=float(wc[j, k]), gauss_newton_rank=int((gn[iu[0], iu[1]] > gn[j, k]).sum()) + 1))
    tkf = os.path.dirname(os.environ['TS_PREP']) + '/prepared_big_tokens.pt'; vf = os.path.dirname(os.path.abspath(__file__)) + '/vocab.json'
    if os.path.exists(tkf) and os.path.exists(vf):          # what the neurons of the top pairs respond to: last context tokens with the highest mean activation
        tk = torch.load(tkf, map_location='cpu', weights_only=True)[:ne].long(); last = tk[:, -2].to(DEV) if tk.shape[1] > 64 else tk[:, -1].to(DEV); inv = {v_: k_ for k_, v_ in json.load(open(vf)).items()}; nv = int(last.max()) + 1
        cnt = torch.bincount(last, minlength=nv).to(dt); ok = cnt >= 20; names = {}
        for j in sorted({p[q] for p in cp['top_pairs'][:15] for q in ('j', 'k')}):
            mean_act = torch.zeros(nv, device=DEV, dtype=dt).index_add_(0, last, phi0[:, j]) / cnt.clamp(min=1); mean_act[~ok] = -1e9; names[j] = ' '.join(inv[int(t)].replace('Ġ', '·').replace('Ċ', '\\n') for t in mean_act.topk(7).indices.tolist())
        cp['top_last_tokens'] = names
    out['coupling'] = cp; arrays['mi'] = mi.float().cpu(); arrays['cmi'] = cmi.float().cpu(); arrays['overlaps'] = {k: o.float().cpu() for k, o in ov.items()}; arrays['actc'] = actc.float().cpu(); arrays['rc'] = rc.float().cpu()
    print(T(), 'coupling:', {k: cp[k] for k in ('sum_pairwise_mi', 'top1pct_share_mi', 'spearman_mi', 'spearman_cmi')}, flush=True); save(); print('QOBS_DONE')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--src', required=True); ap.add_argument('--q', required=True); ap.add_argument('--qb', default=''); ap.add_argument('--n', type=int, default=65498); ap.add_argument('--beta', type=float, required=True)
    ap.add_argument('--gamma', type=float, required=True); ap.add_argument('--K', type=int, default=64); ap.add_argument('--ne', type=int, default=16384); ap.add_argument('--chunk', type=int, default=512); ap.add_argument('--seed', type=int, default=89)
    main(ap.parse_args())
