"""Does the posterior itself look bent in a neuron's rescaling coordinates? Marginals from the reference-chain samples (not slices). 17 Dec 2026, NOTEBOOK 15.74.
For neuron j and a posterior sample: s_j = component of the neuron's incoming displacement along its trained incoming weights, as a fraction of their norm;
t_j = the same for its readout row. (s_j, t_j) are the coordinates of the fixed-direction planes of q_screen.py --dir trained, but here every other coordinate is
integrated over the posterior instead of held fixed.
Per neuron and per chain: corr(s, t); bend = c * sd(s)^2 / sd(residual) from the least-squares fit t = a + b s + c s^2 (how far the conditional mean of t moves off its
straight line over one s.d. of s, in units of the scatter about the line); skewness of s and of t. Mean over the 8 chains, s.e. from the spread over chains.
Null: the same statistics for (s_j, t_k) with k = j + 128 mod 256 (another neuron's readout).
Usage: q_marg.py <prepared_big.pt> <samples.pt> <n> <gamma> <out prefix> <title>
"""
import sys, json, math, torch, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
torch.set_default_dtype(torch.float64)
prep, samp, n, gamma, out, title = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5], sys.argv[6]
d = torch.load(prep, weights_only=True, map_location='cpu'); a0 = d['A'] @ d['V']; m, dd = a0.shape; D0 = d['x'].shape[1]; sg = gamma ** -.5
w0 = torch.linalg.lstsq(d['x'][:n], d['u'][:n]).solution.T.contiguous(); rs = torch.load(samp, map_location='cpu').double(); C, T = rs.shape[:2]; assert rs.shape[2:] == (m, D0 + dd), rs.shape
s = sg * torch.einsum('ctjk,jk->ctj', rs[..., :D0], w0) / w0.square().sum(1); t = sg * torch.einsum('ctjk,jk->ctj', rs[..., D0:], a0) / a0.square().sum(1)          # (C, T, m)


def stats(s, t):
    sc = s - s.mean(1, keepdim=True); tc = t - t.mean(1, keepdim=True); ss = sc.std(1); ts = tc.std(1); corr = (sc * tc).mean(1) / (ss * ts)
    X = torch.stack([torch.ones_like(s), s, s.square()], -1).permute(0, 2, 1, 3); Y = t.permute(0, 2, 1)[..., None]; beta = torch.linalg.lstsq(X, Y).solution; res = (Y - X @ beta)[..., 0].std(-1)
    bend = beta[..., 2, 0] * ss.square() / res; skew = lambda v, sd: (v ** 3).mean(1) / sd ** 3
    return dict(corr=corr, bend=bend, skew_s=skew(sc, ss), skew_t=skew(tc, ts), sd_s=ss, sd_t=ts, mean_s=s.mean(1), mean_t=t.mean(1))


def summ(st):
    o = {}
    for k, v in st.items(): mu = v.mean(0); se = v.std(0) / math.sqrt(v.shape[0]); o[k] = dict(mean=mu.tolist(), se=se.tolist())
    return o
real = stats(s, t); null = stats(s, t.roll(m // 2, 2)); R, N = summ(real), summ(null); z = lambda o, k: np.array(o[k]['mean']) / np.array(o[k]['se'])
line = {}
for k in ('corr', 'bend', 'skew_s', 'skew_t'):
    zr, zn = z(R, k), z(N, k); mr = np.array(R[k]['mean']); mn = np.array(N[k]['mean'])
    line[k] = dict(median=float(np.median(mr)), q05=float(np.quantile(mr, .05)), q95=float(np.quantile(mr, .95)), min=float(mr.min()), max=float(mr.max()), frac_absz_above_3=float((abs(zr) > 3).mean()), mean_over_neurons=float(mr.mean()), se_of_that=float(mr.std() / math.sqrt(m)),
                   null_median=float(np.median(mn)), null_q05=float(np.quantile(mn, .05)), null_q95=float(np.quantile(mn, .95)), null_frac_absz_above_3=float((abs(zn) > 3).mean()), null_mean_over_neurons=float(mn.mean()))
summary = dict(chains=C, kept_per_chain=T, sd_s_median=float(np.median(R['sd_s']['mean'])), sd_t_median=float(np.median(R['sd_t']['mean'])), mean_s_median=float(np.median(R['mean_s']['mean'])), mean_t_median=float(np.median(R['mean_t']['mean'])), stats=line)
json.dump(dict(summary=summary, per_neuron=R, null=N), open(out + '.json', 'w')); print(json.dumps(summary))
bz = np.array(R['bend']['mean']); order = np.argsort(-abs(bz)); sel = list(order[:8]) + list(np.argsort(abs(bz - np.median(bz)))[:4]); fig, axs = plt.subplots(3, 4, figsize=(13, 9.8)); cols = plt.cm.viridis(np.linspace(0, .9, C))
for ax, j in zip(axs.flat, sel):
    for c in range(C): ax.plot(s[c, :, j], t[c, :, j], '.', ms=2.5, color=cols[c], alpha=.6)
    S_, T_ = s[:, :, j].flatten().numpy(), t[:, :, j].flatten().numpy(); cv = np.cov(S_, T_); mu = np.array([S_.mean(), T_.mean()]); th = np.linspace(0, 2 * math.pi, 200); L = np.linalg.cholesky(cv)
    for r in (1, 2, 3): e = mu[:, None] + r * L @ np.stack([np.cos(th), np.sin(th)]); ax.plot(e[0], e[1], color='#c8442b', lw=1.1)
    xs = np.linspace(S_.min(), S_.max(), 100); cf = np.polyfit(S_, T_, 2); ax.plot(xs, np.polyval(cf, xs), color='k', lw=1.4); ax.plot(0, 0, '+', color='k', ms=9)
    ax.set_title('neuron %d: bend %.2f ± %.2f, corr %.2f ± %.2f' % (j, bz[j], R['bend']['se'][j], R['corr']['mean'][j], R['corr']['se'][j]), fontsize=8); ax.tick_params(labelsize=7)
for ax in axs[-1]: ax.set_xlabel("s: neuron's incoming displacement along its\ntrained incoming weights (fraction of their norm)", fontsize=8)
for ax in axs[:, 0]: ax.set_ylabel("t: neuron's readout displacement along its\ntrained readout weights (fraction of their norm)", fontsize=8)
fig.legend(handles=[plt.Line2D([], [], marker='.', ls='', color=cols[C // 2], label='posterior samples (%d chains × %d kept; colour = chain)' % (C, T)), plt.Line2D([], [], color='#c8442b', lw=1.2, label='Gaussian with the samples\' mean and covariance (1, 2, 3 s.d.)'),
                    plt.Line2D([], [], color='k', lw=1.4, label='quadratic fit of t on s'), plt.Line2D([], [], marker='+', ls='', color='k', label='trained weights')], loc='lower center', ncol=4, fontsize=8, frameon=False)
fig.suptitle('%s\nPosterior marginals (not slices) in each neuron\'s own rescaling coordinates. Top two rows: the 8 neurons with the largest bend; bottom: 4 median neurons.\nbend = shift of the mean of t off its straight line over one s.d. of s, in units of the scatter; ± is the s.e. over chains' % title, fontsize=9.5)
fig.tight_layout(rect=(0, .04, 1, .92)); fig.savefig(out + '.png', dpi=150)
