"""Split R-hat of reference chains over simple per-neuron scalars (NOTEBOOK 15.84). Usage: q_rhat.py <cell dir with ref/samples.pt> [more dirs]
samples.pt: chains x kept x 256 x 129 (65 incoming incl. bias, 64 readout), prior-whitened displacement. Scalars: per-neuron squared norm of the incoming block (256), of the
readout block (256), total squared norm (1). Each chain is split in halves; R-hat = sqrt(((n-1)/n W + B/n) / W) over the 2 x chains sequences. Also the same with whole chains
grouped by start (first half of the chains: trained weights; second half: prior draws): difference of group means in units of the pooled within-chain s.d."""
import json, sys, torch
def rhat(x):                                                    # x: sequences x n x scalars
    n = x.shape[1]; m = x.mean(1); W = x.var(1, unbiased=True).mean(0); B = n * m.var(0, unbiased=True); return torch.sqrt(((n - 1) / n * W + B / n) / W)
for d in sys.argv[1:]:
    s = torch.load(f'{d}/ref/samples.pt', map_location='cpu', weights_only=False); s = s['samples'] if isinstance(s, dict) and 'samples' in s else s
    s = s.double(); C, T = s.shape[:2]; f = torch.cat([(s[..., :65] ** 2).sum(-1), (s[..., 65:] ** 2).sum(-1), (s ** 2).sum((-1, -2))[..., None]], -1)   # C x T x 513
    h = T // 2; sp = torch.cat([f[:, :h], f[:, h:2 * h]], 0); r = rhat(sp); rw = rhat(f); g = C // 2
    sd = f.var(1, unbiased=True).mean(0).sqrt(); gap = (f[:g].mean((0, 1)) - f[g:].mean((0, 1))).abs() / sd
    q = lambda v: [round(float(torch.quantile(v, p)), 3) for p in (.5, .9, .99, 1.)]
    out = dict(dir=d, shape=list(s.shape), split_rhat_q50_q90_q99_max=q(r), split_rhat_total=round(float(r[-1]), 3), n_above_1p1=int((r > 1.1).sum()), n_above_1p25=int((r > 1.25).sum()),
               worst=[('W' if i < 256 else 'A' if i < 512 else 'total', int(i % 256), round(float(r[i]), 3)) for i in torch.argsort(r, descending=True)[:5].tolist()],
               whole_chain_rhat_q50_q90_q99_max=q(rw), start_gap_in_sd_q50_q90_q99_max=q(gap), n_start_gap_above_1sd=int((gap > 1).sum()))
    print('RHAT', json.dumps(out), flush=True)
