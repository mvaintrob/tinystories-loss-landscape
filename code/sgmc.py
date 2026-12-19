"""Minibatch (stochastic-gradient) sampler for the joint (W, A) true-CE posterior, to be judged against full-batch HMC on the same cell.

Target: p(x) ~ exp(-|x|^2/2 - beta * L(x)), L = mean CE over the context pool (n contexts of the prepared file).
Sampler: underdamped Langevin, unit mass, friction --fric, BAOAB splitting, ONE gradient per step from a minibatch of --B contexts
drawn with replacement from the pool, independently for every chain (so the pool plays the role of the population). --B >= n uses the
full gradient: that run isolates the discretisation error.

What the minibatch does, to leading order: the gradient error xi has covariance C = beta^2 Sigma_g / B (Sigma_g = covariance over
contexts of the per-context gradient), it enters the momentum as h*xi per step, i.e. as extra momentum diffusion h*C per unit time
next to the thermostat's 2*fric. For a quadratic action the energy balance and the virial identity then give exactly
    E|p|^2 - d = h tr C / (2 fric),        E[U] - E_exact[U] = h tr C / (4 fric) = h beta^2 tr Sigma_g / (4 fric B)      (*)
(U = |x|^2/2 + beta L). tr Sigma_g is measured here in closed form from per-context gradient norms, so (*) is a prediction that every
run tests: 'pred_dU' against the measured shift from HMC, and 'pred_p2' against the measured kinetic excess.
--dU sets h from (*) for a target shift instead of giving --h.

Writes <out>/trace.json, <out>/ref/samples.pt (chains, S, m, D; the layout cecond.py --ce reads), <out>/summary.json.
Usage: sgmc.py --out <dir> --n --beta --gamma --B 256 (--h 0.01 | --dU 1.0) --fric 1 --T 300 --warmT 20 [--init <samples.pt>|ckpt|prior]
       [--hmc <ref/trace.json> --hmcwarm 1200]      (env: TS_LOSS=ce TS_PREP TS_CODE as for mf.py)
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.environ.get('TS_CODE', '/workspace/ts_meanfield_20261206'))
import torch, torch.nn.functional as F
import mf as M
DEV = 'cuda'


class Pool:
    def __init__(self, pr, cap=1.2e8):
        self.pr = pr; self.n = pr.n; self.sig = pr.sigma; self.beta = pr.beta; self.vocab = pr.Um.shape[1]; self.cap = cap

    def ce(self, x, idx):
        """x (C,m,D) joint state, idx (C,B) context indices per chain -> per-context CE (C,B)."""
        pr = self.pr; w = x[..., :pr.D0]; b = x[..., pr.D0:]
        phi = F.gelu(pr.u[idx] + self.sig * torch.einsum('cbd,cmd->cbm', pr.x[idx], w), approximate='tanh')
        dr = (phi - pr.phi0[idx]) @ pr.a + self.sig * torch.einsum('cbm,cmd->cbd', phi, b)
        lg = pr.ln(pr.h[idx] + dr @ pr.V.T) @ pr.Um
        return lg.logsumexp(-1) - lg.gather(-1, pr.y[idx][..., None])[..., 0]

    def chunk(self, C):
        return max(1, int(self.cap // (C * self.vocab)))

    def grad(self, x, idx):
        """Gradient of |x|^2/2 + (beta/B) sum_batch CE per chain, and the batch-mean CE."""
        C, B = idx.shape; g = torch.zeros_like(x); tot = torch.zeros(C, device=DEV); cb = self.chunk(C)
        for lo in range(0, B, cb):
            with torch.enable_grad():
                xx = x.detach().requires_grad_(True); ce = self.ce(xx, idx[:, lo:lo + cb]); gg, = torch.autograd.grad(ce.sum(), xx)
            g += gg; tot += ce.detach().sum(1)
        return x + (self.beta / B) * g, tot / B

    @torch.no_grad()
    def full(self, x, ids=None):
        """Pool-mean CE per chain (over the contexts ids, if given: a fixed evaluation subset of a large pool)."""
        C = len(x); tot = torch.zeros(C, device=DEV); cb = self.chunk(C); ids = torch.arange(self.n, device=DEV) if ids is None else ids
        for lo in range(0, len(ids), cb):
            tot += self.ce(x, ids[lo:lo + cb].expand(C, -1)).sum(1)
        return tot / len(ids)

    def noise(self, x, nc=2048, seed=5):
        """tr Sigma_g per chain at x: mean_n |g_n|^2 - |mean_n g_n|^2 over nc pool contexts, g_n = gradient of context n's CE in the
        whitened joint coordinates:  g_n[W_k] = sigma phi'_nk (gz_n . at_k) x_n,  g_n[b_k] = sigma phi_nk gz_n,  at = a + sigma b."""
        pr = self.pr; C = len(x); w = x[..., :pr.D0]; b = x[..., pr.D0:]; at = pr.a + self.sig * b
        gen = torch.Generator(device=DEV); gen.manual_seed(seed); nc = min(nc, self.n); ids = torch.randperm(self.n, device=DEV, generator=gen)[:nc]
        sq = torch.zeros(C, device=DEV); gW = torch.zeros_like(w); gb = torch.zeros_like(b); cb = self.chunk(C)
        for lo in range(0, nc, cb):
            idx = ids[lo:lo + cb].expand(C, -1)
            with torch.enable_grad():
                pre = (pr.u[idx] + self.sig * torch.einsum('cbd,cmd->cbm', pr.x[idx], w)).requires_grad_(True); phi = F.gelu(pre, approximate='tanh')
                p1, = torch.autograd.grad(phi.sum(), pre); phi = phi.detach()
                dr = ((phi - pr.phi0[idx]) @ pr.a + self.sig * torch.einsum('cbm,cmd->cbd', phi, b)).requires_grad_(True)
                lg = pr.ln(pr.h[idx] + dr @ pr.V.T) @ pr.Um; ce = lg.logsumexp(-1) - lg.gather(-1, pr.y[idx][..., None])[..., 0]; gz, = torch.autograd.grad(ce.sum(), dr)
            s = p1 * torch.einsum('cbd,cmd->cbm', gz, at)
            sq += self.sig ** 2 * (pr.x[idx].square().sum(-1) * s.square().sum(-1) + phi.square().sum(-1) * gz.square().sum(-1)).sum(1)
            gW += self.sig * torch.einsum('cbm,cbd->cmd', s, pr.x[idx]); gb += self.sig * torch.einsum('cbm,cbd->cmd', phi, gz)
        return sq / nc - (gW / nc).square().sum((1, 2)) - (gb / nc).square().sum((1, 2))


def check(P, a):
    """The batched per-chain loss against mf.py's own action; the closed-form per-context gradients against autograd."""
    pr = P.pr; torch.manual_seed(3); x = .5 * torch.randn(2, pr.m, pr.D, device=DEV); idx = torch.arange(min(P.n, 512), device=DEV).expand(2, -1)
    ids0 = torch.arange(min(P.n, 4096), device=DEV); mine = .5 * x.square().sum((1, 2)) + P.beta * P.full(x, ids0); ref = pr.sub(ids0).U(x); g, _ = P.grad(x, idx)
    xx = x.clone().requires_grad_(True); sub = pr.sub(idx[0]); gr, = torch.autograd.grad(sub.U(xx).sum(), xx)
    out = dict(U_rel_err=float((mine - ref).abs().max() / ref.abs().max()), grad_rel_err=float((g - gr).norm() / gr.norm()))
    nc = min(P.n, 96); ids = torch.arange(nc, device=DEV); G = []
    for i in range(nc):                                                   # autograd per-context gradients for chain 0
        xx = x[:1].clone().requires_grad_(True); gi, = torch.autograd.grad(P.ce(xx, ids[i:i + 1][None]).sum(), xx); G.append(gi.reshape(-1))
    G = torch.stack(G); tr_auto = float(G.square().sum(1).mean() - G.mean(0).square().sum())
    # closed form on the same nc contexts (first nc of the pool)
    pr_ids = ids.expand(1, -1); w = x[:1, :, :pr.D0]; b = x[:1, :, pr.D0:]; at = pr.a + P.sig * b
    with torch.enable_grad():
        pre = (pr.u[pr_ids] + P.sig * torch.einsum('cbd,cmd->cbm', pr.x[pr_ids], w)).requires_grad_(True); phi = F.gelu(pre, approximate='tanh'); p1, = torch.autograd.grad(phi.sum(), pre); phi = phi.detach()
        dr = ((phi - pr.phi0[pr_ids]) @ pr.a + P.sig * torch.einsum('cbm,cmd->cbd', phi, b)).requires_grad_(True)
        lg = pr.ln(pr.h[pr_ids] + dr @ pr.V.T) @ pr.Um; ce = lg.logsumexp(-1) - lg.gather(-1, pr.y[pr_ids][..., None])[..., 0]; gz, = torch.autograd.grad(ce.sum(), dr)
    s = p1 * torch.einsum('cbd,cmd->cbm', gz, at)
    sq = P.sig ** 2 * (pr.x[pr_ids].square().sum(-1) * s.square().sum(-1) + phi.square().sum(-1) * gz.square().sum(-1)).sum(1) / nc
    gW = P.sig * torch.einsum('cbm,cbd->cmd', s, pr.x[pr_ids]) / nc; gb = P.sig * torch.einsum('cbm,cbd->cmd', phi, gz) / nc
    tr_closed = float(sq[0] - gW.square().sum() - gb.square().sum()); out.update(trSigma_autograd=tr_auto, trSigma_closed=tr_closed, trSigma_rel_err=abs(tr_closed - tr_auto) / abs(tr_auto)); return out


def stats(v, C):
    """v (C, S) -> mean, and the standard error from the spread of chain means."""
    v = torch.as_tensor(v).double(); cm = v.mean(1); return float(cm.mean()), float(cm.std() / C ** .5)


def main(a):
    pr = M.Problem(a.n, a.beta, a.gamma); P = Pool(pr); os.makedirs(f'{a.out}/ref', exist_ok=True); t0 = time.time(); C = a.chains; d = pr.m * pr.D
    ck = check(P, a); print('CHECK', json.dumps(ck), flush=True); assert max(ck['U_rel_err'], ck['grad_rel_err'], ck['trSigma_rel_err']) < 1e-8, 'batched loss / gradients disagree with the reference'
    torch.manual_seed(a.seed)
    if a.init in ('ckpt', 'prior', 'mixed'):                              # mixed: first half of the chains at the checkpoint, second half at prior draws
        x = torch.randn(C, pr.m, pr.D, device=DEV)
        if a.init == 'ckpt': x.zero_()
        if a.init == 'mixed': x[:C // 2] = 0.
    else:
        rs = torch.load(a.init); x = rs[torch.arange(C) % rs.shape[0], -1 - (torch.arange(C) // rs.shape[0])].double().to(DEV); del rs
    full = a.B >= P.n; B = P.n if full else a.B
    trS = P.noise(x); trS_mean = float(trS.mean()); coef = 0. if full else a.beta ** 2 * trS_mean / (4. * a.fric * B)      # predicted shift of E[U] per unit h
    h = a.h if a.h > 0 else min(a.hmax, a.dU / coef)
    cdec = math.exp(-a.fric * h); cn = math.sqrt(1. - cdec * cdec); steps = int(round(a.T / h)); warm = int(round(a.warmT / h)); ev = max(1, int(round(a.evalT / h))); sv = max(1, int(round(a.saveT / h)))
    head = dict(args=vars(a), h=h, steps=steps, warm=warm, full_batch=full, trSigma_start=trS.tolist(), pred_dU=coef * h, pred_p2_excess_per_dim=2. * coef * h / d, check=ck)
    print('HEAD', json.dumps(head), flush=True)
    def batch():
        return torch.arange(P.n, device=DEV).expand(C, -1) if full else torch.randint(P.n, (C, B), device=DEV)
    gen = torch.Generator(device=DEV); gen.manual_seed(77); evids = torch.randperm(P.n, device=DEV, generator=gen)[:a.evaln] if 0 < a.evaln < P.n else None      # large pool: loss on a fixed random subset
    p = torch.randn_like(x); g, _ = P.grad(x, batch()); trace = []; samples = []; p2s = torch.zeros(C, device=DEV); p2n = 0
    for k in range(1, warm + steps + 1):
        p = p - .5 * h * g; x = x + .5 * h * p; p = cdec * p + cn * torch.randn_like(p); x = x + .5 * h * p; g, bce = P.grad(x, batch()); p = p - .5 * h * g
        if k > warm:
            p2s += p.square().sum((1, 2)); p2n += 1
        if k % ev == 0:
            L = P.full(x, evids); row = dict(k=k, t=k * h, bL=(a.beta * L).tolist(), x2=x.square().sum((1, 2)).tolist(), p2_per_dim=(p.square().sum((1, 2)) / d).tolist(), batch_ce=bce.tolist(), seconds=time.time() - t0)
            trace.append(row)
            if len(trace) % 20 == 1:
                print(f'[{time.time() - t0:6.0f}s] k {k} t {k * h:.1f} bL {sum(row["bL"]) / C:.1f} x2/2 {.5 * sum(row["x2"]) / C:.1f} p2/d {sum(row["p2_per_dim"]) / C:.5f}', flush=True)
                json.dump(trace, open(f'{a.out}/trace.json', 'w'))
            if not all(math.isfinite(v) for v in row['bL']):
                print('DIVERGED', flush=True); break
        if k > warm and (k - warm) % sv == 0:
            samples.append(x.float().cpu())
    json.dump(trace, open(f'{a.out}/trace.json', 'w')); torch.save(torch.stack(samples, 1), f'{a.out}/ref/samples.pt')
    post = [r for r in trace if r['k'] > warm]; bL = torch.tensor([r['bL'] for r in post]).T; x2 = torch.tensor([r['x2'] for r in post]).T
    trE = P.noise(x); res = dict(head, bL=stats(bL, C), half_x2=stats(.5 * x2, C), U=stats(bL + .5 * x2, C), p2_excess_per_dim=float((p2s / max(1, p2n) / d - 1.).mean()), p2_excess_se=float((p2s / max(1, p2n) / d).std() / C ** .5),
               trSigma_end=trE.tolist(), pred_dU_end=(0. if full else a.beta ** 2 * float(trE.mean()) / (4. * a.fric * B) * h), evals=len(post), seconds=time.time() - t0)
    if a.hmc:
        tr = [r for r in json.load(open(a.hmc)) if r['k'] >= a.hmcwarm]; hb = torch.tensor([r['action'] for r in tr]).T; hx = torch.tensor([r['w2'] for r in tr]).T; Ch = hb.shape[0]
        res['hmc'] = dict(bL=stats(hb, Ch), half_x2=stats(.5 * hx, Ch), U=stats(hb + .5 * hx, Ch), evals=len(tr))
        res['shift'] = {k2: dict(d=res[k2][0] - res['hmc'][k2][0], se=math.hypot(res[k2][1], res['hmc'][k2][1])) for k2 in ('bL', 'half_x2', 'U')}
    json.dump(res, open(f'{a.out}/summary.json', 'w'), indent=1); print('SUMMARY', json.dumps({k2: v for k2, v in res.items() if k2 not in ('args', 'trSigma_start', 'trSigma_end', 'check')}), flush=True); print('SGMC_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=4096); ap.add_argument('--beta', type=float, default=3000.); ap.add_argument('--gamma', type=float, default=1e4)
    ap.add_argument('--B', type=int, default=256); ap.add_argument('--h', type=float, default=0.); ap.add_argument('--dU', type=float, default=1.); ap.add_argument('--hmax', type=float, default=.05)
    ap.add_argument('--fric', type=float, default=1.); ap.add_argument('--T', type=float, default=300.); ap.add_argument('--warmT', type=float, default=20.); ap.add_argument('--evalT', type=float, default=.5)
    ap.add_argument('--saveT', type=float, default=5.); ap.add_argument('--chains', type=int, default=8); ap.add_argument('--seed', type=int, default=11); ap.add_argument('--init', default='ckpt')
    ap.add_argument('--hmc', default=''); ap.add_argument('--hmcwarm', type=int, default=1200); ap.add_argument('--evaln', type=int, default=0)
    main(ap.parse_args())
