"""Compact Gaussian (pack/gauss/<cell>__<tag>: mu.npy, tri.npy float32 upper triangle, meta.json) -> gauss_gvi.pt as the scripts read it. Usage: q_unpack.py <pack dir> <out .pt>"""
import sys, json, os, numpy as np, torch
src, out = sys.argv[1:3]; meta = json.load(open(src + '/meta.json')); n = meta['n']; assert meta['tri'] == 'upper'; Ls = torch.zeros(n, n, dtype=torch.float64); iu = torch.triu_indices(n, n)
Ls[iu[0], iu[1]] = torch.from_numpy(np.load(src + '/tri.npy')).double(); ld = float(Ls.diagonal().abs().log().sum()); assert abs(ld - meta['logdet']) < 1e-3, (ld, meta['logdet'])
os.makedirs(os.path.dirname(out), exist_ok=True); torch.save(dict(mu=torch.from_numpy(np.load(src + '/mu.npy')).double(), Ls=Ls, logdet=meta['logdet'], args=meta.get('args'), iters=meta.get('iters'), unpacked_from=src), out); print('UNPACKED', out, 'logdet', meta['logdet'], 'recomputed', ld)
