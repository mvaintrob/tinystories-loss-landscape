"""NOTEBOOK 15.88: how much of the dense Gaussian on W is cross-neuron structure? Takes a fitted dense Gaussian (dict mu, Ls with covariance Ls Ls^T, logdet = half log det
covariance; coordinates neuron-major, 256 neurons x 65 incoming weights) and writes two per-neuron-block Gaussians with the same mean:
  marg: each neuron's 65 x 65 covariance block kept (same per-neuron marginals as the dense fit; the block Gaussian closest to it in KL(dense || block));
  prec: each neuron's 65 x 65 precision block kept (the block Gaussian closest to it in KL(block || dense), the direction of the fit objective).
Prints the Gaussian-to-Gaussian KL divergences on the W marginal (nats, total over the 16,640 incoming weights), also for fully factorised (diagonal) versions.
Usage: q_blockdiag.py <gauss file> <out dir>"""
import sys, json, torch
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'; m, D = 256, 65; N = m * D
g = torch.load(sys.argv[1], map_location=DEV, weights_only=False); Ls = g['Ls'].double(); mu = g['mu'].double().reshape(-1).cpu(); assert Ls.shape == (N, N)
Sig = Ls @ Ls.T; Sig = .5 * (Sig + Sig.T); del Ls; ld = float(torch.linalg.slogdet(Sig)[1]); P = torch.cholesky_inverse(torch.linalg.cholesky(Sig)); P = .5 * (P + P.T); ar = torch.arange(m, device=DEV)
blk = lambda M: M.view(m, D, m, D)[ar, :, ar, :].clone(); out = dict(src=sys.argv[1], half_logdet_file=float(g['logdet']), half_logdet_recomputed=.5 * ld)
def kls(Sb, Pb, name):          # Sb, Pb: m x D x D blocks of the block Gaussian's covariance and precision
    ldb = float(torch.linalg.slogdet(Sb)[1].sum()); tr_PSb = float((blk(P) * Sb.transpose(1, 2)).sum()); tr_PbS = float((Pb * blk(Sig).transpose(1, 2)).sum())
    out[name] = dict(KL_block_dense=.5 * (tr_PSb - N + ld - ldb), KL_dense_block=.5 * (tr_PbS - N + ldb - ld), half_logdet=.5 * ldb)
    print(name, json.dumps(out[name]), flush=True)
for name, Sb in (('marg', blk(Sig)), ('prec', torch.linalg.inv(blk(P)))):
    Sb = .5 * (Sb + Sb.transpose(1, 2)); kls(Sb, torch.linalg.inv(Sb), name); Lb = torch.linalg.cholesky(Sb); L = torch.zeros(N, N, dtype=torch.float64)
    for j in range(m): L[j * D:(j + 1) * D, j * D:(j + 1) * D] = Lb[j].cpu()
    torch.save(dict(mu=mu, Ls=L, logdet=float(Lb.diagonal(dim1=1, dim2=2).log().sum()), src=sys.argv[1], kind=name), f'{sys.argv[2]}/gauss_{name}.pt'); del L
for name, v in (('diag_marg', Sig.diagonal()), ('diag_prec', 1 / P.diagonal())):          # fully factorised, analytic only
    ldb = float(v.log().sum()); out[name] = dict(KL_block_dense=.5 * (float((P.diagonal() * v).sum()) - N + ld - ldb), KL_dense_block=.5 * (float((Sig.diagonal() / v).sum()) - N + ldb - ld)); print(name, json.dumps(out[name]), flush=True)
c = Sig / (Sig.diagonal().sqrt()[:, None] * Sig.diagonal().sqrt()[None, :]); c4 = c.view(m, D, m, D); within = float(c4[ar, :, ar, :].square().sum()) - N; total = float(c.square().sum()) - N
out['corr_sq_within_neuron'] = within; out['corr_sq_across_neurons'] = total - within; print('squared correlations: within neuron', within, 'across neurons', total - within, flush=True)
json.dump(out, open(f'{sys.argv[2]}/blockdiag.json', 'w'), indent=1); print('QBLOCKDIAG_DONE')
