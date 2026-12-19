"""Loss fields for two quadratic losses centred at the trained model (17 Dec; LayerNorm-free last block), in the (base, gz, Mz) format mf.py loads
with TS_RECENTER (quadratic in dz, the displacement of the final normalised residual):
  klq : per-context softmax curvature, NO linear term:  L_n = dz^T M_n dz / 2  = second-order expansion of KL(trained prediction || perturbed prediction);
        zero at the trained weights, non-negative, nats per token.
  mse : plain squared distance of the block's output from the trained model's (centred over the 64 residual coordinates, as the final layer does):
        L_n = c |dr - mean(dr)|^2 / 2, one scale c for every context, chosen so that the mean curvature trace over contexts equals that of klq.
Usage (env as for a twin cell, TS_LOSS=lnq, TS_RECENTER unset): q_fields.py <n> <outdir>
"""
import json, os, sys, torch
sys.path.insert(0, os.environ['TS_CODE']); import mf as M
n = int(sys.argv[1]); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
assert M.LOSS == 'lnq' and not M.RECENTER and not M.QKL
pr = M.Problem(n, 1., 1e4); assert pr.ln_fixed and pr.Mz is not None; d = pr.d; lw = pr.lnp[0]; DEV = lw.device
Tm = pr.V.T @ (torch.eye(d, device=DEV) - 1. / d) @ torch.diag(lw)                  # dz = dr @ Tm
tr = torch.empty(n, device=DEV); Hbar = torch.zeros(d, d, device=DEV)
for lo in range(0, n, 4096):
    Hh = Tm @ pr.Mz[lo:lo + 4096] @ Tm.T; tr[lo:lo + 4096] = Hh.diagonal(dim1=-2, dim2=-1).sum(-1); Hbar += Hh.sum(0)
Hbar /= n; c = float(tr.mean()) / (d - 1); ev = torch.linalg.eigvalsh(Hbar)
zero = dict(base=torch.zeros(n, dtype=pr.base.dtype), gz=torch.zeros(n, d, dtype=pr.gz.dtype))
torch.save(dict(zero, Mz=pr.Mz.cpu()), f'{out}/klq.pt')
Mm = (c * torch.diag(1. / lw.square())).cpu(); torch.save(dict(zero, Mz=Mm[None].expand(n, d, d).contiguous()), f'{out}/mse.pt')
chk = Tm @ Mm.to(DEV) @ Tm.T                                                          # should be c (I - 11^T/d) in output coordinates (V = identity here)
info = dict(n=n, d=d, mse_scale_c=c, klq_trace_mean=float(tr.mean()), klq_trace_quantiles=torch.quantile(tr, torch.tensor([.01, .1, .5, .9, .99], device=DEV, dtype=tr.dtype)).tolist(), klq_trace_max=float(tr.max()),
            mean_curvature_eigs_output=dict(min=float(ev[0]), second=float(ev[1]), median=float(ev[d // 2]), max=float(ev[-1])), lw_abs_min=float(lw.abs().min()), lw_abs_max=float(lw.abs().max()),
            mse_output_hessian_trace=float(chk.diagonal().sum()), mse_output_hessian_offdiag_max=float((chk - torch.diag(chk.diagonal())).abs().max()), base_trained_ce=float(pr.base.mean()),
            trained_gradient_rms_per_context=float(pr.gz.square().sum(1).mean().sqrt()), trained_mean_gradient_norm=float(pr.gz.mean(0).norm()))
json.dump(info, open(f'{out}/info.json', 'w'), indent=1); print(json.dumps(info, indent=1)); print('QFIELDS_DONE')
