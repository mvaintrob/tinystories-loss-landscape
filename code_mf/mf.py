"""Cavity mean field for the collapsed last-MLP quadratic surrogate (fresh implementation).

Target (identical to legacy_core.Target, checked numerically by `check`):
  S(W) = |W|^2/2 + const + sum_k { t[gr_k.dp_k + lam_k |dp_k|^2/2] + logdet(I + tau_k K)/2
                                   - (t^2 sigma^2/2) F_k^T K (I + tau_k K)^-1 F_k }
  K = sum_i f_i f_i^T, dp = sum_i f_i a_i^T - f0 a, F_k = gr_k + lam_k dp_k,
  f_i = sqrt(q) gelu(u_i + sigma X w_i), t = beta/n, tau_k = t sigma^2 lam_k, a_i = (A V)_i.
  k runs over the 64 output-metric eigendirections (one lam_k is zero, so nothing divides by lam).
Exact single-neuron conditional given the others (rank-one update), with
  M_k = (I + tau_k K_{\\i})^-1, kappa_k = f^T M_k f, nu_k = F_{\\i,k}^T M_k f:
  s_i(w) = sum_k { log(1 + tau_k kappa_k)/2
                   + (t/2) (2 a_k nu_k + lam_k a_k^2 kappa_k - t sigma^2 nu_k^2) / (1 + tau_k kappa_k) }
Mean field: replace K_{\\i}, F_{\\i} by their self-consistent product-measure means.
"""
import argparse, json, math, os, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F

BASE = Path('/workspace/ts_meanfield_20261206')
ROOT = Path(os.environ.get('TS_ROOT', str(BASE)))     # separate output root for a repaired loss
CFILE = os.environ.get('TS_C')                          # optional per-context isotropic curvature c_n (repair)
LOSS = os.environ.get('TS_LOSS')                        # None: collapsed quadratic. 'quad'|'lnq'|'ce': joint (W, readout) action
FIXW = bool(os.environ.get('TS_FIXW'))                   # incoming weights frozen at the checkpoint: state is the readout perturbation b only
FIXA = bool(os.environ.get('TS_FIXA'))                   # joint action with the readout held at the checkpoint: state is W only
OFF = int(os.environ.get('TS_OFF', 0))
QKL = bool(os.environ.get('TS_QKL'))                     # drop the per-context linear term of the shared quadratic: non-negative excess loss, minimised at the checkpoint
RECENTER = os.environ.get('TS_RECENTER')                # re-centred twin: file with the fields (base, gz, Mz) of a quadratic in dz built by code/twin_recentre.py; replaces the expansion at the trained weights ('lnq' only)
PREP = Path(os.environ.get('TS_PREP', '/workspace/ts_sampling_stability_20261202/data/prepared.pt'))   # TS_PREP: e.g. the LayerNorm-free model
LEGACY = '/workspace/ts_sampling_stability_20261202/code'
torch.set_default_dtype(torch.float64)
DEV = 'cuda'


def save_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj, indent=1)); tmp.replace(path)


def save_pt(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp'); torch.save(obj, tmp); tmp.replace(path)


class _ChunkCE(torch.autograd.Function):
    """True CE of one chunk of contexts as a function of its residual displacement, storing only its gradient (first order only)."""
    @staticmethod
    def forward(ctx, dr, pr, lo):
        sl = slice(lo, lo + dr.shape[1])
        with torch.enable_grad():
            x = dr.detach().requires_grad_(True)
            lg = pr.ln(pr.h[sl] + x @ pr.V.T) @ pr.Um
            ce = lg.logsumexp(-1) - lg.gather(-1, pr.y[sl].expand(len(x), -1)[..., None])[..., 0]
            g, = torch.autograd.grad(ce.sum(), x)
        ctx.save_for_backward(g)
        return ce.detach()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, go):
        return go[..., None] * ctx.saved_tensors[0], None, None


class Problem:
    def __init__(self, n=1024, beta=300., gamma=1000.):
        d = torch.load(PREP, weights_only=True, map_location=DEV)
        if OFF:                                                 # TS_OFF: start the context set at this offset (disjoint subsets of one file)
            nc = len(d['x']); d = {k: (v[OFF:] if torch.is_tensor(v) and v.dim() and len(v) == nc else v) for k, v in d.items()}
        self.n, self.beta, self.gamma = n, beta, gamma
        self.x, self.u = d['x'][:n], d['u'][:n]
        self.sq = d['q'][:n].sqrt()
        self.lam = d['lam']
        self.sigma = gamma ** -.5
        self.t = beta / n
        self.tau = self.t * self.sigma ** 2 * self.lam          # (d,)
        self.a = d['A'] @ d['V']
        self.m, self.d = self.a.shape
        self.D = self.x.shape[1]
        self.gr = (d['g'][:n] @ d['V']) / self.sq[:, None]
        if QKL:
            self.gr = torch.zeros_like(self.gr)
        f0 = F.gelu(self.u, approximate='tanh') * self.sq[:, None]
        self.dp0 = -f0 @ self.a
        self.const = beta * float(d['base'][:n].mean())
        # Repair: curvature of context n in output direction k is q_n lam_k + c_n (c = 0 is the original loss).
        self.q = d['q'][:n]
        self.c = torch.load(CFILE, map_location=DEV)['c'][:n].double() if CFILE else None
        self.phi0 = F.gelu(self.u, approximate='tanh')
        self.eye_m = torch.eye(self.m, device=DEV)
        if LOSS:
            self.joint_setup(d)

    PER_CONTEXT = ('x', 'u', 'sq', 'gr', 'q', 'phi0', 'h', 'y', 'z0', 'base', 'gz', 'Mz', 'gh', 'wt', 'dp0')

    def sub(self, idx):
        """The same problem on a subset of its contexts at the same beta (weight per context beta / len(idx)): a minibatch or a data subset."""
        import copy
        s = copy.copy(self)
        for a in self.PER_CONTEXT:
            v = getattr(self, a, None)
            if v is not None:
                setattr(s, a, v[idx])
        s.n = len(idx); s.t = self.beta / s.n; s.tau = s.t * self.sigma ** 2 * self.lam
        return s

    def joint_setup(self, d):
        """Joint state x (B,m,D0+d): incoming weights w and outgoing readout perturbation b of each neuron, both N(0,1) a priori.
        Residual displacement of context n (rotated coords): drot = (phi-phi0) a + sigma phi b.
        quad: the shared-metric quadratic (integrating b reproduces `collapsed`).
        lnq : LayerNorm exact, softmax to second order -> quadratic in the normalised residual z, bounded on the sphere.
        ce  : true cross-entropy."""
        n = self.n
        self.D0 = self.D; self.D = self.d if FIXW else self.D0 if FIXA else self.D0 + self.d
        self.h, self.y, self.Um, self.V = d['h'][:n], d['y'][:n], d['unembed'], d['V']
        self.lnp = (d['ln_weight'], d['ln_bias'], float(d['eps']))
        self.ln_fixed = bool(d.get('ln_fixed', 0))                               # LayerNorm removed: centring and a fixed scale, affine in h
        self.z0 = self.ln(self.h)
        self.base = torch.empty(n, device=DEV); self.gz = torch.empty(n, self.d, device=DEV)      # n; n,d
        Mz = torch.empty(n, self.d, self.d, device=DEV) if n <= 70000 else None  # softmax curvature: only 'lnq' uses it; skipped at large n
        for lo in range(0, n, 64):                                               # chunked: never holds n x vocabulary
            lg0 = self.z0[lo:lo + 64] @ self.Um; yy = self.y[lo:lo + 64]
            self.base[lo:lo + 64] = lg0.logsumexp(-1) - lg0.gather(1, yy[:, None])[:, 0]
            pp = lg0.softmax(-1); mu = pp @ self.Um.T
            if Mz is not None:
                Mz[lo:lo + 64] = (self.Um[None] * pp[:, None, :]) @ self.Um.T - mu[:, :, None] * mu[:, None, :]
            pp[torch.arange(len(yy)), yy] -= 1.; self.gz[lo:lo + 64] = pp @ self.Um.T
        self.Mz = Mz
        if RECENTER:
            f = torch.load(RECENTER, map_location=DEV); assert LOSS == 'lnq' and not OFF and len(f['base']) >= n, 'TS_RECENTER fields are for the first contexts of the file, lnq only'
            self.base, self.gz, self.Mz = f['base'][:n].to(self.base.dtype), f['gz'][:n].to(self.gz.dtype), f['Mz'][:n].to(self.gz.dtype)
        self.gh = self.gr * self.sq[:, None]
        self.wt = self.q[:, None] * self.lam

    def ln(self, x):
        if self.ln_fixed:
            return (x - x.mean(-1, keepdim=True)) * self.lnp[0] + self.lnp[1]
        return F.layer_norm(x, (self.d,), self.lnp[0], self.lnp[1], self.lnp[2])

    def drot(self, x):
        if FIXW:
            return self.sigma * (self.phi0 @ x), self.phi0.expand(len(x), -1, -1)
        w = x[..., :self.D0]
        phi = F.gelu(self.u + self.sigma * torch.einsum('nd,bmd->bnm', self.x, w), approximate='tanh')
        dr = (phi - self.phi0) @ self.a
        if not FIXA:
            dr = dr + self.sigma * (phi @ x[..., self.D0:])
        return dr, phi

    def losses(self, dr, kind):
        """Per-context loss (B,n) at rotated residual displacement dr (B,n,d)."""
        if kind == 'quad':
            return self.base + (self.gh * dr).sum(-1) + .5 * (self.wt * dr.square()).sum(-1)
        if kind == 'ce' and self.n > 3072 and dr.requires_grad:                  # large n: keep only d CE / d dr per chunk, not the logits
            return torch.cat([_ChunkCE.apply(dr[:, lo:lo + 256], self, lo) for lo in range(0, self.n, 256)], 1)
        dz = self.ln(self.h + dr @ self.V.T) - self.z0
        if kind == 'lnq':
            return self.base + (self.gz * dz).sum(-1) + .5 * (dz * torch.einsum('nkl,bnl->bnk', self.Mz, dz)).sum(-1)
        out = []
        for lo in range(0, self.n, 256):
            lg = (self.z0[lo:lo + 256] + dz[:, lo:lo + 256]) @ self.Um
            out.append(lg.logsumexp(-1) - lg.gather(-1, self.y[lo:lo + 256].expand(len(dr), -1)[..., None])[..., 0])
        return torch.cat(out, 1)

    def local_U(self, x):
        """For true CE: a function equal to U to second order at the single point x (m,D), built from the exact CE gradient and
        Hessian in the normalised residual. Its Hessian at x is the exact Hessian of U, without pushing tangents through the vocabulary."""
        with torch.no_grad():
            dr, _ = self.drot(x[None]); zx = self.ln(self.h + dr[0] @ self.V.T)
            g = torch.empty(self.n, self.d, device=DEV); Mx = torch.empty(self.n, self.d, self.d, device=DEV)
            for lo in range(0, self.n, 64):
                pp = (zx[lo:lo + 64] @ self.Um).softmax(-1); mu = pp @ self.Um.T
                Mx[lo:lo + 64] = (self.Um[None] * pp[:, None, :]) @ self.Um.T - mu[:, :, None] * mu[:, None, :]
                pp[torch.arange(len(pp)), self.y[lo:lo + 64]] -= 1.; g[lo:lo + 64] = pp @ self.Um.T

        def U(v):
            xx = v.view(1, self.m, self.D)
            d2, _ = self.drot(xx); dz = self.ln(self.h + d2[0] @ self.V.T) - zx
            return .5 * v.square().sum() + self.t * ((g * dz).sum() + .5 * (dz * torch.einsum('nkl,nl->nk', Mx, dz)).sum())
        return U

    def joint(self, x, parts=False):
        dr, phi = self.drot(x)
        act = self.t * self.losses(dr, LOSS).sum(1)
        if parts:
            return act, dict(ktrace=self.sigma ** 2 * (phi.square() * self.q[:, None]).sum((1, 2)), dr=dr, phi=phi)
        return act

    def feat(self, w):
        """w (B,m,D) -> f (B,n,m)."""
        return F.gelu(self.u + self.sigma * torch.einsum('nd,bmd->bnm', self.x, w), approximate='tanh') * self.sq[:, None]

    def feat_site(self, w):
        """w (m,C,D) -> f (m,C,n)."""
        return F.gelu(self.u.T[:, None, :] + self.sigma * torch.einsum('nd,mcd->mcn', self.x, w), approximate='tanh') * self.sq

    def collapsed(self, w, parts=False):
        """Readout-integrated action without the W prior, (B,)."""
        if LOSS:
            return self.joint(w, parts)
        if self.c is not None:
            return self.collapsed_repaired(w, parts)
        f = self.feat(w)
        dp = self.dp0 + f @ self.a
        Fk = self.gr + dp * self.lam
        energy = self.t * ((self.gr * dp).sum((1, 2)) + .5 * (dp.square() * self.lam).sum((1, 2)))
        gram = f.mT @ f
        L = torch.linalg.cholesky(self.eye_m + self.tau[:, None, None] * gram[:, None])      # B,d,m,m
        z = torch.linalg.solve_triangular(L, (f.mT @ Fk).mT[..., None], upper=False)
        reg = -.5 * self.t ** 2 * self.sigma ** 2 * z.square().sum((1, 2, 3))
        ld = L.diagonal(dim1=-2, dim2=-1).log().sum((1, 2))
        act = self.const + energy + ld + reg
        if parts:
            return act, dict(logdet=ld, regression=reg, energy=energy,
                             ktrace=self.sigma ** 2 * f.square().sum((1, 2)), f=f, gram=gram)
        return act

    def collapsed_repaired(self, w, parts=False):
        """Same integral with per-context curvature q_n lam_k + c_n: two Gram matrices instead of one."""
        phi = F.gelu(self.u + self.sigma * torch.einsum('nd,bmd->bnm', self.x, w), approximate='tanh')
        dp = (phi - self.phi0) @ self.a                                   # B,n,d  rotated residual displacement at the readout prior mean
        gh = self.gr * self.sq[:, None]                                   # gradient in rotated coordinates
        wt = self.q[:, None] * self.lam + self.c[:, None]                 # n,d
        Fk = gh + wt * dp
        energy = self.t * ((gh * dp).sum((1, 2)) + .5 * (wt * dp.square()).sum((1, 2)))
        gq = (phi * self.q[:, None]).mT @ phi; gc = (phi * self.c[:, None]).mT @ phi
        P = self.eye_m + self.t * self.sigma ** 2 * (self.lam[:, None, None] * gq[:, None] + gc[:, None])
        L = torch.linalg.cholesky(P)
        z = torch.linalg.solve_triangular(L, (phi.mT @ Fk).mT[..., None], upper=False)
        reg = -.5 * self.t ** 2 * self.sigma ** 2 * z.square().sum((1, 2, 3))
        ld = L.diagonal(dim1=-2, dim2=-1).log().sum((1, 2))
        act = self.const + energy + ld + reg
        if parts:
            return act, dict(logdet=ld, regression=reg, energy=energy, ktrace=self.sigma ** 2 * (phi.square() * self.q[:, None]).sum((1, 2)),
                             phi=phi, L=L, z=z, Fk=Fk, dp=dp)
        return act

    def U(self, w):
        return .5 * w.square().sum((1, 2)) + self.collapsed(w)


def sym_sqrt(A, iters=60, tol=1e-9):
    """Symmetric PD square root. eigh below N = 20k; above that (where the GPU and CPU eigensolvers both fail) the coupled
    Newton-Schulz iteration Y -> A^1/2, Z -> A^-1/2, using only matrix products."""
    N = A.shape[0]
    if N <= 20000:
        ev, Q = torch.linalg.eigh(A)
        return (Q * ev.sqrt()) @ Q.T
    v = torch.randn(N, 1, device=A.device)
    for _ in range(30):
        v = A @ v; v /= v.norm()
    c = 1.05 * float((v.T @ A @ v))
    Y = A / c; Z = torch.eye(N, device=A.device)
    for k in range(iters):
        T = Z @ Y; T.mul_(-.5); T.diagonal().add_(1.5)                 # T = (3I - ZY)/2
        err = float((T - torch.eye(N, device=A.device)).abs().max()) if k % 5 == 4 else 1.
        Y = Y @ T; Z = T @ Z; del T
        if err < tol:
            break
    del Z
    Y = .5 * (Y + Y.T) * c ** .5
    return Y


def hmc_step(U, w, eps, L, ev):
    """One Metropolis-corrected HMC transition. ev = number of trailing event dims."""
    dims = tuple(range(-ev, 0))

    def ug(w):
        w = w.detach().requires_grad_(True)
        u = U(w)
        g, = torch.autograd.grad(u.sum(), w)
        return u.detach(), g

    u0, g = ug(w)
    p = torch.randn_like(w)
    h0 = u0 + .5 * p.square().sum(dims)
    wn = w
    p = p - .5 * eps * g
    for l in range(L):
        wn = wn + eps * p
        u, g = ug(wn)
        p = p - (eps if l < L - 1 else .5 * eps) * g
    h1 = u + .5 * p.square().sum(dims)
    prob = torch.nan_to_num((h0 - h1).clamp(max=0).exp(), nan=0.)
    acc = torch.rand_like(prob) < prob
    w = torch.where(acc[(...,) + (None,) * ev], wn.detach(), w)
    return w, prob, torch.where(acc, u, u0)


def cmd_check(args):
    pr = Problem(args.n, args.beta, args.gamma)
    sys.path.insert(0, LEGACY)
    from legacy_core import Target
    data = torch.load(PREP, weights_only=True, map_location=DEV)
    T = Target(data, args.n, args.beta, args.gamma, device=DEV)
    g = torch.Generator(device=DEV).manual_seed(1)
    out = {}
    for scale in (0., .3, 1., 3.):
        w = scale * torch.randn(3, pr.m, pr.D, device=DEV, generator=g)
        mine, ref = pr.collapsed(w), T.action(w)
        out[str(scale)] = dict(mine=mine.tolist(), legacy=ref.tolist(), max_abs_diff=float((mine - ref).abs().max()))
    # rank-one single-site identity: exact s_i difference equals full action difference
    w = .5 * torch.randn(1, pr.m, pr.D, device=DEV, generator=g)
    i = 7
    f = pr.feat(w)[0]
    keep = torch.arange(pr.m, device=DEV) != i
    Kc = f[:, keep] @ f[:, keep].T
    M = torch.linalg.inv(torch.eye(pr.n, device=DEV) + pr.tau[:, None, None] * Kc)      # d,n,n
    Fc = pr.gr + (pr.dp0 + f[:, keep] @ pr.a[keep]) * pr.lam

    def site(fi):
        Mf = M @ fi                                             # d,n
        kap = Mf @ fi; nu = (Fc.T * Mf).sum(1); a = pr.a[i]
        return (.5 * torch.log1p(pr.tau * kap) + .5 * pr.t * (2 * a * nu + pr.lam * a * a * kap
                - pr.t * pr.sigma ** 2 * nu * nu) / (1 + pr.tau * kap)).sum()

    w2 = w.clone(); w2[0, i] = torch.randn(pr.D, device=DEV, generator=g) * 2
    f2 = pr.feat(w2)[0]
    out['site_identity'] = dict(full=float(pr.collapsed(w2) - pr.collapsed(w)), site=float(site(f2[:, i]) - site(f[:, i])))
    out['tau_max'] = float(pr.tau.max()); out['const'] = pr.const
    print(json.dumps(out, indent=1))
    save_json(ROOT / 'check.json', out)


def cmd_ref(args):
    pr = Problem(args.n, args.beta, args.gamma)
    out = ROOT / args.tag; out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    B = args.chains
    w = torch.zeros(B, pr.m, pr.D, device=DEV)
    w[B // 2:] = torch.randn(B - B // 2, pr.m, pr.D, device=DEV)   # second half: prior starts
    log_eps = math.log(args.eps)
    keep = args.steps // args.thin
    samples = torch.empty(B, keep, pr.m, pr.D, dtype=torch.float32)
    s1 = torch.zeros(B, pr.m, pr.D, device=DEV); s2 = torch.zeros(B, pr.m, pr.D, pr.D, device=DEV)
    trace = []
    t0 = time.time(); count = 0
    for k in range(args.warmup + args.steps):
        eps = math.exp(log_eps) * (.9 + .2 * torch.rand(()).item())
        w, prob, u = hmc_step(pr.U, w, eps, args.leap, 2)
        if k < args.warmup:
            log_eps += (float(prob.mean()) - .8) / math.sqrt(k + 1) * 1.5
        else:
            j = k - args.warmup
            s1 += w; s2 += torch.einsum('bmi,bmj->bmij', w, w); count += 1
            if j % args.thin == 0:
                samples[:, j // args.thin] = w.float().cpu()
        if k % 10 == 0:
            with torch.no_grad():
                act, parts = pr.collapsed(w, parts=True)
            trace.append(dict(k=k, acc=float(prob.mean()), eps=math.exp(log_eps), action=act.tolist(),
                              ktrace=parts['ktrace'].tolist(), w2=w.square().sum((1, 2)).tolist()))
        if k % 250 == 0:
            print(k, f'{time.time() - t0:.0f}s acc {float(prob.mean()):.2f} eps {math.exp(log_eps):.4f}',
                  'action', [round(v, 1) for v in trace[-1]['action']], flush=True)
            save_json(out / 'trace.json', trace)
    save_json(out / 'trace.json', trace)
    save_pt(out / 'moments.pt', dict(mean=(s1 / count).cpu(), second=(s2 / count).cpu(), count=count, args=vars(args)))
    save_pt(out / 'samples.pt', samples)
    print('REF_DONE', time.time() - t0, flush=True)


def build_fields(pr, Ef, Eff):
    """Per-neuron cavity fields from product-measure moments Ef (m,n), Eff (m,n,n).

    Spectral form: K_{\\i} = E diag(ev) E^T per neuron, so all 64 resolvents are diagonal.
    """
    Kbar = Eff.sum(0)
    dp_all = pr.dp0 + Ef.T @ pr.a
    E = torch.empty(pr.m, pr.n, pr.n, device=DEV)
    Wk = torch.empty(pr.m, pr.n, pr.d, device=DEV); G = torch.empty(pr.m, pr.n, pr.d, device=DEV)
    for lo in range(0, pr.m, 32):
        hi = min(lo + 32, pr.m)
        ev, Ei = torch.linalg.eigh(Kbar - Eff[lo:hi])
        ev = ev.clamp(min=0)
        Fi = pr.gr + (dp_all - Ef[lo:hi, :, None] * pr.a[lo:hi, None, :]) * pr.lam          # b,n,d
        Wi = 1 / (1 + ev[:, :, None] * pr.tau)                                             # b,n,d
        E[lo:hi] = Ei; Wk[lo:hi] = Wi; G[lo:hi] = Wi * (Ei.mT @ Fi)
    return dict(E=E, Wk=Wk, G=G, Kbar=Kbar)


def site_potential(pr, fields):
    E, Wk, G = fields['E'], fields['Wk'], fields['G']
    a = pr.a[:, None, :]

    def U(w):
        ft = pr.feat_site(w) @ E                              # m,C,n in the cavity eigenbasis
        kap = ft.square() @ Wk                                # m,C,d
        nu = ft @ G                                           # m,C,d
        den = 1 + pr.tau * kap
        s = .5 * torch.log(den) + .5 * pr.t * (2 * a * nu + pr.lam * a * a * kap - pr.t * pr.sigma ** 2 * nu * nu) / den
        return .5 * w.square().sum(-1) + s.sum(-1)
    return U


def cmd_mf(args):
    pr = Problem(args.n, args.beta, args.gamma)
    out = ROOT / args.tag; out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    C = args.chains
    w = torch.zeros(pr.m, C, pr.D, device=DEV)
    log_eps = torch.full((pr.m, 1, 1), math.log(args.eps), device=DEV)
    with torch.no_grad():
        f = pr.feat_site(w)
    Ef = f.mean(1); Eff = torch.einsum('mcn,mck->mnk', f, f) / C
    hist = []; t0 = time.time()
    total = args.outer + args.final
    s1 = torch.zeros(pr.m, pr.D, device=DEV); s2 = torch.zeros(pr.m, pr.D, pr.D, device=DEV); cnt = 0
    keep = []
    for it in range(total):
        final = it >= args.outer
        if not final or it == args.outer:
            fields = build_fields(pr, Ef, Eff)   # frozen during the final phase
        U = site_potential(pr, fields)
        nf = torch.zeros_like(Ef); nff = torch.zeros_like(Eff); c = 0; accs = []
        for j in range(args.inner):
            eps = log_eps.exp() * (.9 + .2 * torch.rand(pr.m, 1, 1, device=DEV))
            w, prob, u = hmc_step(U, w, eps, args.leap, 1)
            accs.append(prob.mean(1))
            if it < args.adapt:
                log_eps += ((prob.mean(1) - .8) * .3)[:, None, None]
            if j >= args.inner // 5:
                with torch.no_grad():
                    f = pr.feat_site(w)
                nf += f.mean(1); nff += torch.einsum('mcn,mck->mnk', f, f) / C; c += 1
                if final:
                    s1 += w.mean(1); s2 += torch.einsum('mci,mcj->mij', w, w) / C; cnt += 1
                    if j % 5 == 0:
                        keep.append(w.float().cpu())
        nf /= c; nff /= c
        dK = float((nff.sum(0) - Eff.sum(0)).norm() / Eff.sum(0).norm())
        if not final:
            rho = .5 if it < args.burn else 1. / (it - args.burn + 2)
            Ef = (1 - rho) * Ef + rho * nf; Eff = (1 - rho) * Eff + rho * nff
        acc = torch.stack(accs).mean(0)
        row = dict(it=it, final=final, dK=dK, acc_mean=float(acc.mean()), acc_min=float(acc.min()),
                   eps_med=float(log_eps.exp().median()), eps_min=float(log_eps.exp().min()),
                   w2=float(w.square().sum(-1).mean()), w2_max_neuron=float(w.square().sum(-1).mean(1).max()),
                   ktrace=float(pr.sigma ** 2 * torch.einsum('mnn->', nff)), seconds=time.time() - t0)
        hist.append(row); print(json.dumps(row), flush=True)
        save_json(out / 'history.json', hist)
    save_pt(out / 'moments.pt', dict(mean=(s1 / cnt).cpu(), second=(s2 / cnt).cpu(), count=cnt, Ef=Ef.cpu(),
                                     Kbar=fields['Kbar'].cpu(), eps=log_eps.exp().flatten().cpu(), args=vars(args)))
    save_pt(out / 'samples.pt', torch.stack(keep, 1).reshape(pr.m, -1, pr.D))   # m,S,D
    print('MF_DONE', time.time() - t0, flush=True)


def gauss_kl(m0, S0, m1, S1):
    """KL(N0||N1), batched over leading dims."""
    L1 = torch.linalg.cholesky(S1); L0 = torch.linalg.cholesky(S0)
    A = torch.linalg.solve_triangular(L1, L0, upper=False)
    dm = torch.linalg.solve_triangular(L1, (m1 - m0)[..., None], upper=False)[..., 0]
    D = m0.shape[-1]
    return .5 * (A.square().sum((-1, -2)) + dm.square().sum(-1) - D
                 + 2 * (L1.diagonal(dim1=-2, dim2=-1).log().sum(-1) - L0.diagonal(dim1=-2, dim2=-1).log().sum(-1)))


def cmd_analyze(args):
    pr = Problem(args.n, args.beta, args.gamma)
    ref = torch.load(ROOT / args.ref / 'moments.pt', weights_only=False)
    rs = torch.load(ROOT / args.ref / 'samples.pt')                       # B,S,m,D float32
    B = ref['mean'].shape[0]
    groups = dict(ckpt=list(range(B // 2)), prior=list(range(B // 2, B)), all=list(range(B)),
                  ckpt_even=list(range(0, B // 2, 2)), ckpt_odd=list(range(1, B // 2, 2)))
    refg = args.refgroup

    def pooled(idx):
        mu = ref['mean'][idx].mean(0); return mu, ref['second'][idx].mean(0) - mu[:, :, None] * mu[:, None, :]
    eyeD = torch.eye(pr.D)
    res = dict(ref_group=refg)
    mu_r, S_r = pooled(groups[refg])
    zero = torch.zeros_like(mu_r); I = eyeD.expand_as(S_r)
    kl_prior = gauss_kl(zero, I, mu_r, S_r)
    kl_prior_rev = gauss_kl(mu_r, S_r, zero, I)
    table = dict(kl_prior_to_ref=kl_prior, kl_ref_to_prior=kl_prior_rev, ref_mean_sq=mu_r.square().sum(1))
    floor = {}
    for a_, b_ in (('ckpt_even', 'ckpt_odd'), ('ckpt', 'prior')):
        ma, Sa = pooled(groups[a_]); mb, Sb = pooled(groups[b_])
        k = gauss_kl(ma, Sa, mb, Sb)
        floor[f'{a_}_vs_{b_}'] = dict(sum_kl=float(k.sum()), max_kl=float(k.max()), argmax=int(k.argmax()),
                                      mean_diff_sq=float((ma - mb).square().sum()))
        table[f'kl_{a_}_to_{b_}'] = k
    res['reference_self_consistency'] = floor
    # per-chain mean R-hat style: between-chain variance of per-neuron means over within variance, worst coordinate
    cm = ref['mean'][groups[refg]]
    within = S_r.diagonal(dim1=-2, dim2=-1)
    res['ref_between_over_within_max'] = float((cm.var(0) / within).max())
    res['ref_sum_kl_ref_to_prior'] = float(kl_prior_rev.sum())
    res['ref_sum_mean_sq'] = float(mu_r.square().sum())
    flagged = [148, 11, 16, 64, 59]
    for tag in args.mf:
        mf = torch.load(ROOT / tag / 'moments.pt', weights_only=False)
        mu_m = mf['mean']; S_m = mf['second'] - mu_m[:, :, None] * mu_m[:, None, :]
        k_mr = gauss_kl(mu_m, S_m, mu_r, S_r); k_rm = gauss_kl(mu_r, S_r, mu_m, S_m)
        dm = (mu_m - mu_r).square().sum(1)
        cos = (mu_m * mu_r).sum() / (mu_m.norm() * mu_r.norm())
        # variance along the reference's most contracted and most expanded direction per neuron
        ev, evec = torch.linalg.eigh(S_r)
        lo_dir, hi_dir = evec[:, :, 0], evec[:, :, -1]
        var_lo = torch.einsum('mi,mij,mj->m', lo_dir, S_m, lo_dir); var_hi = torch.einsum('mi,mij,mj->m', hi_dir, S_m, hi_dir)
        # skewness along the reference mean-shift direction
        ms = torch.load(ROOT / tag / 'samples.pt').double()               # m,S,D
        dirn = mu_r / mu_r.norm(dim=1, keepdim=True)
        pm = torch.einsum('msd,md->ms', ms, dirn)
        pr_ = torch.einsum('bsmd,md->mbs', rs[groups[refg]].double(), dirn).reshape(pr.m, -1)

        def skew(x):
            x = x - x.mean(1, keepdim=True); return (x ** 3).mean(1) / (x ** 2).mean(1) ** 1.5
        sk_m, sk_r = skew(pm), skew(pr_)
        # product-measure configurations on the exact action
        S = min(256, ms.shape[1]); g = torch.Generator().manual_seed(0)
        idx = torch.stack([torch.randperm(ms.shape[1], generator=g)[:S] for _ in range(pr.m)])
        prod = torch.gather(ms, 1, idx[:, :, None].expand(-1, -1, pr.D)).transpose(0, 1).to(DEV)   # S,m,D
        acts, kts = [], []
        with torch.no_grad():
            for lo in range(0, S, 32):
                a_, p_ = pr.collapsed(prod[lo:lo + 32], parts=True); acts.append(a_); kts.append(p_['ktrace'])
        acts = torch.cat(acts).cpu(); kts = torch.cat(kts).cpu()
        r = dict(sum_kl_mf_to_ref=float(k_mr.sum()), sum_kl_ref_to_mf=float(k_rm.sum()),
                 sum_kl_prior_to_ref=float(kl_prior.sum()), sum_kl_ref_to_prior=float(kl_prior_rev.sum()),
                 mean_shift_sq_ref=float(mu_r.square().sum()), mean_shift_sq_mf=float(mu_m.square().sum()),
                 mean_diff_sq=float(dm.sum()), mean_cosine=float(cos),
                 mean_fraction_unexplained=float(dm.sum() / mu_r.square().sum()),
                 var_ratio_ref_min_dir=dict(ref_median=float(ev[:, 0].median()), mf_median=float(var_lo.median()),
                                            log_ratio_rms=float((var_lo / ev[:, 0]).log().square().mean().sqrt())),
                 var_ratio_ref_max_dir=dict(ref_median=float(ev[:, -1].median()), mf_median=float(var_hi.median()),
                                            log_ratio_rms=float((var_hi / ev[:, -1]).log().square().mean().sqrt())),
                 skew_corr=float(torch.corrcoef(torch.stack([sk_m, sk_r]))[0, 1]),
                 skew_rms=dict(ref=float(sk_r.square().mean().sqrt()), mf=float(sk_m.square().mean().sqrt())),
                 product_collapsed_action=dict(mean=float(acts.mean()), sd=float(acts.std())),
                 product_ktrace=dict(mean=float(kts.mean()), sd=float(kts.std())),
                 worst_neurons=[dict(neuron=int(i), kl_mf_to_ref=float(k_mr[i]), kl_ref_to_mf=float(k_rm[i]),
                                     kl_ref_to_prior=float(kl_prior_rev[i]), ref_mean_sq=float(mu_r[i].square().sum()),
                                     mf_mean_sq=float(mu_m[i].square().sum()), mean_diff_sq=float(dm[i]))
                                for i in k_rm.argsort(descending=True)[:10]],
                 flagged=[dict(neuron=i, kl_mf_to_ref=float(k_mr[i]), kl_ref_to_mf=float(k_rm[i]),
                               kl_ref_to_prior=float(kl_prior_rev[i]), ref_mean_sq=float(mu_r[i].square().sum()),
                               mf_mean_sq=float(mu_m[i].square().sum()), mean_diff_sq=float(dm[i]),
                               skew_ref=float(sk_r[i]), skew_mf=float(sk_m[i])) for i in flagged])
        res[tag] = r
        table.update({f'{tag}/kl_mf_to_ref': k_mr, f'{tag}/kl_ref_to_mf': k_rm, f'{tag}/mean_diff_sq': dm,
                      f'{tag}/skew_mf': sk_m, f'{tag}/skew_ref': sk_r, f'{tag}/mf_mean_sq': mu_m.square().sum(1)})
    # reference collective observables and single-neuron self-interaction strength
    tr = json.loads((ROOT / args.ref / 'trace.json').read_text())
    wu = ref['args']['warmup']
    post = [t for t in tr if t['k'] >= wu]
    act = torch.tensor([t['action'] for t in post])[:, groups[refg]]; kt = torch.tensor([t['ktrace'] for t in post])[:, groups[refg]]
    res['ref_collapsed_action'] = dict(mean=float(act.mean()), sd=float(act.std()), chain_means=act.mean(0).tolist())
    res['ref_ktrace'] = dict(mean=float(kt.mean()), sd=float(kt.std()))
    W = rs[groups[refg]][:, ::max(1, rs.shape[1] // 16)].reshape(-1, pr.m, pr.D).double().to(DEV)
    with torch.no_grad():
        gram = torch.cat([pr.feat(W[lo:lo + 16]).mT @ pr.feat(W[lo:lo + 16]) for lo in range(0, len(W), 16)])
        ev, Q = torch.linalg.eigh(gram)
        kmax = int(pr.tau.argmax()); kmed = int(pr.tau.argsort()[pr.d // 2])
        si = {}
        for name, k in (('lam_max', kmax), ('lam_median', kmed)):
            tk_ = float(pr.tau[k])
            g = (Q.square() * (ev / (1 + tk_ * ev))[:, None, :]).sum(-1)       # f_i^T M f_i
            tk = (tk_ * g / (1 - tk_ * g)).mean(0)                             # tau kappa_i with neuron i removed
            si[name] = dict(lam=float(pr.lam[k]), tau=tk_, quantiles_over_neurons=torch.quantile(tk, torch.tensor([.1, .5, .9], device=DEV)).tolist(),
                            max=float(tk.max()), argmax=int(tk.argmax()),
                            bare_tau_f2_median=float((tk_ * gram.diagonal(dim1=-2, dim2=-1)).mean(0).median()))
            if name == 'lam_max':
                tkmax = tk
    res['self_interaction_tau_kappa'] = si
    tk = tkmax[None]
    table['tau_kappa'] = tk.mean(0).cpu()
    save_json(ROOT / args.out, res)
    save_pt(ROOT / (args.out.replace('.json', '') + '_table.pt'), table)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['check', 'ref', 'mf', 'analyze'])
    ap.add_argument('--n', type=int, default=1024); ap.add_argument('--beta', type=float, default=300.)
    ap.add_argument('--gamma', type=float, default=1000.); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='run'); ap.add_argument('--chains', type=int, default=16)
    ap.add_argument('--eps', type=float, default=.02); ap.add_argument('--leap', type=int, default=8)
    ap.add_argument('--warmup', type=int, default=1500); ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--thin', type=int, default=10)
    ap.add_argument('--outer', type=int, default=40); ap.add_argument('--inner', type=int, default=25)
    ap.add_argument('--final', type=int, default=12); ap.add_argument('--adapt', type=int, default=15)
    ap.add_argument('--burn', type=int, default=15)
    ap.add_argument('--ref', default='ref'); ap.add_argument('--mf', nargs='*', default=['mf'])
    ap.add_argument('--refgroup', default='ckpt'); ap.add_argument('--out', default='analysis.json')
    args = ap.parse_args()
    globals()['cmd_' + args.cmd](args)
