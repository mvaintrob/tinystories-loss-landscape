"""Single-neuron rescaling planes for ALL neurons, exact, for a quadratic loss centred at the trained model (klq / mse fields of q_fields.py).
17 Dec 2026, NOTEBOOK 15.74. Stand-alone (no mf.py, no fitted Gaussian, no solves): data stay on the CPU, each chunk is computed on the GPU (< 4 GB).

Plane of neuron j through a point c of the joint (W, A) space: incoming row and bias x (1 + s), readout row x (1 + t), everything else fixed at c.
Only neuron j's activation changes, so the block output moves along one fixed 64-vector and the energy is exactly quadratic in t:
    E_j(s, t) = e0(s) + e1(s) t + e2(s) t^2 / 2          (U = |x|^2/2 + beta x mean loss; e's on a log-spaced s grid, both signs)
Points c: the trained weights ('tw', the exact mode of these losses) and last samples of reference chains ('s<k>': chains 0-3 started at the trained
weights, 4-7 at prior draws). Data sets: prefixes of the cell's contexts, the cell, and two disjoint blocks from the end of the context pool.
Per neuron: slice non-Gaussianity KL(slice || Gaussian with the same mean and covariance), bend of the valley floor, etc. (slice_stats).
Usage: q_screen.py --out <prefix> --prep prepared_big.pt --fields <klq|mse>.pt --loss klq|mse --n --beta --gamma [--samples ref/samples.pt] [--pool prepared_pool.pt]
"""
import argparse, json, math, os, time, torch, torch.nn.functional as F
DEV = 'cuda'
gelu = lambda v: F.gelu(v, approximate='tanh')


def slice_stats(s, e):
    """s (ns,), e (m, ns, 3) -> per-neuron statistics of the slice density exp(-(e0 + e1 t + e2 t^2/2)) on the (s, t) plane."""
    e0, e1, e2 = e.unbind(-1); f = e0 - e1.square() / (2 * e2) + .5 * e2.log(); f = f - f.min(1, keepdim=True).values; w = (-f).exp()
    ds = torch.empty_like(s); ds[1:-1] = .5 * (s[2:] - s[:-2]); ds[0] = .5 * (s[1] - s[0]); ds[-1] = .5 * (s[-1] - s[-2])
    Z = (w * ds).sum(1, keepdim=True); p = w * ds / Z; ts = -e1 / e2; vt = 1 / e2
    ms = (p * s).sum(1); vs = (p * (s - ms[:, None]).square()).sum(1); mt = (p * ts).sum(1); vtt = (p * (vt + ts.square())).sum(1) - mt.square(); cst = (p * s * ts).sum(1) - ms * mt
    H = (p * (f + Z.log())).sum(1) + (p * .5 * (2 * math.pi * math.e * vt).log()).sum(1); HG = .5 * ((2 * math.pi * math.e) ** 2 * (vs * vtt - cst.square())).log()
    cdf = p.cumsum(1); qs = {}
    for nm, lv in (('q001', .001), ('q025', .025), ('q50', .5), ('q975', .975), ('q999', .999)):
        qs[nm] = s[(cdf < lv).sum(1).clamp(max=len(s) - 1)]
    wid = (p * vt.sqrt()).sum(1); sl = ((p * s * ts).sum(1) - ms * (p * ts).sum(1)) / vs; res = ts - (p * ts).sum(1, keepdim=True) - sl[:, None] * (s - ms[:, None])     # floor minus its weighted straight-line fit
    inside = (cdf > .005) & (cdf < .995); bend = (res.abs() * inside).max(1).values / wid
    return dict(ng=HG - H, mean_s=ms, sd_s=vs.sqrt(), mean_t=mt, sd_t=vtt.sqrt(), cov_st=cst, corr=cst / (vs * vtt).sqrt(), edge_mass=torch.maximum(p[:, 0], p[:, -1]), width_t=wid, bend=bend, **qs)


@torch.no_grad()
def main(a):
    torch.set_default_dtype(torch.float64); t0 = time.time(); T = lambda: f'[{time.time() - t0:6.0f}s]'
    d = torch.load(a.prep, weights_only=True, map_location='cpu'); n = a.n; a0 = (d['A'] @ d['V']).to(DEV); m, dd = a0.shape; D0 = d['x'].shape[1]; sg = a.gamma ** -.5; beta = a.beta; assert bool(d.get('ln_fixed', 0))
    lw = d['ln_weight'].to(DEV); lb = d['ln_bias'].to(DEV); Um = d['unembed'].to(DEV); Tm = d['V'].to(DEV).T @ (torch.eye(dd, device=DEV) - 1. / dd) @ torch.diag(lw); ln = lambda h: (h - h.mean(-1, keepdim=True)) * lw + lb
    f = torch.load(a.fields, map_location='cpu'); Mz = f['Mz'][:n]; assert float(f['gz'][:n].abs().max()) == 0. and float(f['base'][:n].abs().max()) == 0.; shared = a.loss == 'mse'
    Hs = (Tm @ Mz[0].to(DEV) @ Tm.T) if shared else None
    mk = lambda nm, x, u, H, lab, raw=False: dict(name=nm, x=x, u=u, H=H, n=len(x), label=lab, raw=raw)
    dss = [mk('n%d' % k, d['x'][:k], d['u'][:k], Hs if shared else Mz[:k], 'first %d contexts of the cell' % k, True) for k in (1024, 4096, 16384) if k < n]; dss.append(mk('cell', d['x'][:n], d['u'][:n], Hs if shared else Mz, 'the cell: %d contexts' % n, True))
    sol = torch.linalg.lstsq(d['x'][:n].to(DEV), d['u'][:n].to(DEV)).solution; w0 = sol.T.contiguous(); w0res = float((d['x'][:n].to(DEV) @ sol - d['u'][:n].to(DEV)).norm() / d['u'][:n].norm())
    if a.pool and os.path.exists(a.pool):
        pl = torch.load(a.pool, map_location='cpu', weights_only=True); N = len(pl['x']); assert float((pl['A'] @ pl['V'] - a0.cpu()).abs().max()) < 1e-12
        for nm, lo, hi, lab in (('alt', N - a.nalt, N, 'another sample: %d other contexts' % a.nalt), ('pop', N - a.nalt - a.npop, N - a.nalt, 'larger sample: %d other contexts' % a.npop)):
            if shared: H = Hs
            else:
                H = torch.empty(hi - lo, dd, dd, dtype=torch.float32)
                for c0 in range(0, hi - lo, 16):
                    pp = (ln(pl['h'][lo + c0:min(lo + c0 + 16, hi)].to(DEV)) @ Um).softmax(-1); mm = pp @ Um.T; H[c0:c0 + 16] = (Tm @ ((Um[None] * pp[:, None, :]) @ Um.T - mm[:, :, None] * mm[:, None, :]) @ Tm.T).float().cpu()
            dss.append(mk(nm, pl['x'][lo:hi].clone(), pl['u'][lo:hi].clone(), H, lab)); print(T(), 'data set', nm, hi - lo, 'pool rows', lo, hi, flush=True)
        del pl
    getH = lambda ds, lo, hi: ds['H'] if ds['H'].dim() == 2 else (Tm @ ds['H'][lo:hi].to(DEV) @ Tm.T if ds['raw'] else ds['H'][lo:hi].to(DEV).double())
    sm = torch.logspace(-6, math.log10(a.smax), a.nlog, device=DEV); sgrid = torch.cat([-sm.flip(0), torch.zeros(1, device=DEV), sm])

    def screen(ds, Wb, bb, ck=384):
        at_ = a0 + sg * bb; fx = a.dir == 'trained'; Dj = a0 if fx else at_; eW = w0 / sg + (0 if fx else Wb); eB = Dj / sg; ns = len(sgrid)        # directions: the current weights of the neuron ('sample') or its trained weights ('trained')
        F1 = torch.zeros(m, ns, device=DEV); F2 = torch.zeros_like(F1); F3 = torch.zeros_like(F1); G1 = torch.zeros(m, device=DEV); G2 = torch.zeros_like(G1); L0 = 0.; D1 = torch.zeros_like(F1); D2 = torch.zeros_like(F1); D3 = torch.zeros_like(F1); D4 = torch.zeros_like(F1)
        for lo in range(0, ds['n'], ck):
            x = ds['x'][lo:lo + ck].to(DEV); u = ds['u'][lo:lo + ck].to(DEV); pre0 = u + sg * x @ Wb.T; ph0 = gelu(pre0); dr0 = (ph0 - gelu(u)) @ a0 + sg * ph0 @ bb; H = getH(ds, lo, lo + ck)
            if H.dim() == 2: Hd = dr0 @ H; HA = at_ @ H; A2 = (HA * at_).sum(1)[None].expand(len(x), m); ADA = (HA * Dj).sum(1)[None].expand(len(x), m); ADD = ((Dj @ H) * Dj).sum(1)[None].expand(len(x), m)
            else: Hd = torch.einsum('nkl,nl->nk', H, dr0); HA = torch.einsum('nkl,jl->njk', H, at_); A2 = (HA * at_[None]).sum(-1); ADA = (HA * Dj[None]).sum(-1) if fx else A2; ADD = (torch.einsum('nkl,jl->njk', H, Dj) * Dj[None]).sum(-1) if fx else A2
            L0 += .5 * float((dr0 * Hd).sum()); A1 = Hd @ at_.T; phs = gelu(pre0[:, :, None] + (x @ w0.T)[:, :, None] * sgrid[None, None, :]) if fx else gelu(pre0[:, :, None] * (1 + sgrid)[None, None, :]); ph2 = phs.square()
            F1 += torch.einsum('nms,nm->ms', phs, A1); F2 += torch.einsum('nms,nm->ms', ph2, A2); F3 += torch.einsum('nms,nm->ms', phs, ph0 * A2); G1 += (ph0 * A1).sum(0); G2 += (ph0.square() * A2).sum(0)
            if fx: D1 += torch.einsum('nms,nm->ms', phs, Hd @ Dj.T); D2 += torch.einsum('nms,nm->ms', ph2, ADA); D3 += torch.einsum('nms,nm->ms', phs, ph0 * ADA); D4 += torch.einsum('nms,nm->ms', ph2, ADD)
        w = beta / ds['n']; c0 = w * (L0 + F1 - G1[:, None] + .5 * (F2 - 2 * F3 + G2[:, None])); c1 = w * ((D1 + D2 - D3) if fx else (F1 + F2 - F3)); c2 = w * (D4 if fx else F2)
        e0 = .5 * float(Wb.square().sum() + bb.square().sum()) + sgrid[None] * (Wb * eW).sum(1)[:, None] + .5 * sgrid.square()[None] * eW.square().sum(1)[:, None] + c0
        return torch.stack([e0, (bb * eB).sum(1)[:, None] + c1, eB.square().sum(1)[:, None] + c2], -1), w * L0

    def full_U(ds, Wb, bb, ck=2048):                                             # direct energy at a joint point, for the check
        tot = 0.
        for lo in range(0, ds['n'], ck):
            x = ds['x'][lo:lo + ck].to(DEV); u = ds['u'][lo:lo + ck].to(DEV); ph = gelu(u + sg * x @ Wb.T); dr = (ph - gelu(u)) @ a0 + sg * ph @ bb; H = getH(ds, lo, lo + ck)
            tot += .5 * float((dr * (dr @ H if H.dim() == 2 else torch.einsum('nkl,nl->nk', H, dr))).sum())
        return .5 * float(Wb.square().sum() + bb.square().sum()) + beta * tot / ds['n']
    rs = torch.load(a.samples) if a.samples and os.path.exists(a.samples) else None; bases = {}; out = dict(args=vars(a), loss=a.loss, dims=dict(m=m, D0=D0, d=dd, n=n), sigma=sg, w0_residual=w0res, panels=[], bases={}, screen_stats={}, screen_ng={}, check_screen={},
                                                                                                       datasets={ds['name']: dict(n=ds['n'], label=ds['label']) for ds in dss}); scr = {}
    for nm in [x for x in a.bases.split(',') if x]:
        if nm == 'tw': bases[nm] = (torch.zeros(m, D0, device=DEV), torch.zeros(m, dd, device=DEV), 'the trained weights')
        elif rs is not None:
            x = rs[int(nm[1:]), -1].double().to(DEV); bases[nm] = (x[:, :D0].contiguous(), x[:, D0:].contiguous(), 'a posterior sample (chain %s, started at %s)' % (nm[1:], 'the trained weights' if int(nm[1:]) < rs.shape[0] // 2 else 'a prior draw'))
    cell = [ds for ds in dss if ds['name'] == 'cell'][0]
    for bn, (Wb, bb, lab) in bases.items():
        scr[bn] = {}
        for ds in (dss if bn in a.pop_bases.split(',') else [cell]):
            e, bl = screen(ds, Wb, bb); st = slice_stats(sgrid, e)
            if ds['name'] == 'cell':
                chk = []; eW = w0 / sg + (0 if a.dir == 'trained' else Wb); eB = (a0 if a.dir == 'trained' else a0 + sg * bb) / sg
                for j, si, t in ((3, a.nlog + 40, .3), (100, a.nlog - 60, -.2), (200, a.nlog + 90, .05)):
                    W2 = Wb.clone(); b2 = bb.clone(); W2[j] += sgrid[si] * eW[j]; b2[j] += t * eB[j]; Ud = full_U(ds, W2, b2); chk.append(abs(Ud - float(e[j, si, 0] + e[j, si, 1] * t + .5 * e[j, si, 2] * t * t)) / max(1., abs(Ud)))
                assert max(chk) < 1e-7, chk; out['check_screen'][bn] = chk; out['screen_stats'][bn] = {k: [round(float(v), 7) for v in st[k]] for k in st}
                i0 = a.nlog; h = float(sgrid[i0 + a.ilap]); lap = dict(ss=((e[:, i0 + a.ilap, 0] + e[:, i0 - a.ilap, 0] - 2 * e[:, i0, 0]) / h ** 2).tolist(), st=((e[:, i0 + a.ilap, 1] - e[:, i0 - a.ilap, 1]) / (2 * h)).tolist(), tt=e[:, i0, 2].tolist(),
                                                             g_s=((e[:, i0 + a.ilap, 0] - e[:, i0 - a.ilap, 0]) / (2 * h)).tolist(), g_t=e[:, i0, 1].tolist())          # second-order expansion of the slice at this point (s = t = 0)
                out['bases'][bn] = dict(label=lab, U=float(e[0, i0, 0]), beta_loss=bl, W_norm2_over_Nw=float(Wb.square().mean()), b_norm2_over_Nb=float(bb.square().mean()), local_quadratic=lap)
                ng = st['ng']; print(T(), 'SCREEN', bn, '| U %.1f beta*loss %.1f | slice non-Gaussianity over %d neurons: median %.4f, 90%% %.4f, max %.4f (neuron %d); above 0.05: %d, above 0.5: %d | floor bend (widths) median %.3f max %.3f | rescale per slice s.d. median %.4f | check %.1e'
                                     % (float(e[0, i0, 0]), bl, m, float(ng.median()), float(ng.quantile(.9)), float(ng.max()), int(ng.argmax()), int((ng > .05).sum()), int((ng > .5).sum()), float(st['bend'].median()), float(st['bend'].max()), float(st['sd_s'].median()), max(chk)), flush=True)
            else:
                out['screen_ng'].setdefault(bn, {})[ds['name']] = [round(float(v), 7) for v in st['ng']]; print(T(), '   ', bn, ds['name'], 'non-Gaussianity median %.4f max %.4f' % (float(st['ng'].median()), float(st['ng'].max())), flush=True)
            e0min = e[..., 0].min(1, keepdim=True).values; ee = e.clone(); ee[..., 0] -= e0min; scr[bn][ds['name']] = dict(e=ee.float().cpu(), e0min=e0min[:, 0].cpu())
        torch.save(dict(sgrid=sgrid.cpu(), screen=scr, w0_norm=w0.norm(dim=1).cpu(), a0_norm=a0.norm(dim=1).cpu(), args=vars(a)), a.out + '_screen.pt'); out['seconds'] = time.time() - t0; json.dump(out, open(a.out + '.json', 'w'))
    print('QSCREEN_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--prep', required=True); ap.add_argument('--fields', required=True); ap.add_argument('--loss', required=True); ap.add_argument('--n', type=int, required=True); ap.add_argument('--beta', type=float, required=True)
    ap.add_argument('--gamma', type=float, required=True); ap.add_argument('--samples', default=''); ap.add_argument('--pool', default=''); ap.add_argument('--nalt', type=int, default=65536); ap.add_argument('--npop', type=int, default=262144)
    ap.add_argument('--bases', default='tw,s0,s2,s5,s7'); ap.add_argument('--pop_bases', default='tw,s0'); ap.add_argument('--nlog', type=int, default=120); ap.add_argument('--smax', type=float, default=3.); ap.add_argument('--ilap', type=int, default=50); ap.add_argument('--dir', default='sample')
    main(ap.parse_args())
