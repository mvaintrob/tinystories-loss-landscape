"""Target check for the joint twin: true CE against the quadratic twin at joint posterior samples and at joint prior draws."""
import json, os, sys, torch
sys.path.insert(0, os.environ.get('TS_CODE')); import mf as M
src, n = sys.argv[1], int(sys.argv[2]); pr = M.Problem(n, float(os.environ['TS_BETA']), float(os.environ.get('TS_GAMMA', 1000.))); m, D = pr.m, pr.D
rs = torch.load(f'{src}/ref/samples.pt'); B, S = rs.shape[:2]; X = rs[:, torch.linspace(S // 4, S - 1, 6).long()].reshape(-1, m, D).double().cuda()
torch.manual_seed(0); out = {}
for nm, Y in (('posterior', X), ('prior', torch.randn(16, m, D, device='cuda')), ('checkpoint', torch.zeros(1, m, D, device='cuda'))):
    lq, lc = [], []
    with torch.no_grad():
        for i in range(len(Y)):
            dr, _ = pr.drot(Y[i:i + 1]); lq.append(pr.losses(dr, 'lnq')[0]); lc.append(pr.losses(dr, 'ce')[0])
    lq, lc = torch.stack(lq), torch.stack(lc)
    out[nm] = dict(draws=len(Y), twin_mean=float(lq.mean()), ce_mean=float(lc.mean()), twin_sd_over_draws=float(lq.mean(1).std()) if len(Y) > 1 else None, ce_sd_over_draws=float(lc.mean(1).std()) if len(Y) > 1 else None,
                   per_context_corr=float(torch.corrcoef(torch.stack([lq.flatten(), lc.flatten()]))[0, 1]) if len(Y) > 1 else None,
                   draw_mean_corr=float(torch.corrcoef(torch.stack([lq.mean(1), lc.mean(1)]))[0, 1]) if len(Y) > 2 else None, twin_min_context=float(lq.min()), frac_contexts_twin_negative=float((lq < 0).double().mean()))
print(json.dumps(out, indent=1))
