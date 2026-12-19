"""Large context pool for the 'infinite data' minibatch sampler: every story-start context of the whole TinyStories training file
(first 64 tokens of each story of at least 128 tokens -> next token), through the LayerNorm-free model, in the format mf.py reads.
Same definition of a context as prepared_big.pt (noln.py prep); rows are in file order, duplicates kept (they are repeated draws of the
population). Checks: recomputed logits against the model's, and the first rows against prepared_big.pt where the tokens coincide.
Usage: prep_pool.py --out <prepared_pool.pt> [--bytes 0 (whole file)] [--max 0]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.environ.get('NOLN_CODE', '/workspace/ts_meanfield_20261206'))
import torch, torch.nn.functional as F
import noln as NL
if os.environ.get('NOLN_OUT'):                       # box without the original fine-tune directory: model.pt and prepared_big.pt under NOLN_OUT/noln/
    from pathlib import Path; NL.OUT = Path(os.environ['NOLN_OUT'])
DEV = 'cuda'


def story_starts(nbytes, length, cache):
    if os.path.exists(cache):
        return torch.load(cache)
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    path = hf_hub_download('roneneldan/TinyStories', 'TinyStories-train.txt', repo_type='dataset')
    with open(path, encoding='utf-8', errors='ignore') as f:
        text = f.read(nbytes) if nbytes else f.read()
    stories = [s.strip() for s in text.split('<|endoftext|>')][:-1]; del text; tok = AutoTokenizer.from_pretrained(NL.MODEL); rows = []
    for lo in range(0, len(stories), 4096):
        for ids in tok(['\n' + s for s in stories[lo:lo + 4096]])['input_ids']:
            if len(ids) >= length:
                rows.append(ids[:65])
        if (lo // 4096) % 50 == 0: print('tokenised', lo, 'stories, kept', len(rows), flush=True)
    t = torch.tensor(rows); torch.save(t, cache); return t


@torch.no_grad()
def main(a):
    t0 = time.time(); tk = story_starts(a.bytes, 128, a.out.replace('.pt', '_tokens.pt')).long()      # a token file placed there beforehand is used as is (rebuilding prepared_big.pt)
    if a.max: tk = tk[:a.max]
    n = len(tk); print('contexts', n, flush=True)
    model, groups = NL.load_model(NL.OUT / 'noln' / 'model.pt'); model = model.double().eval()
    assert all(float(l.alpha) >= 1. for g in groups.values() for l in g), 'LayerNorm not fully removed'
    blk = model.transformer.h[-1]; lnf = model.transformer.ln_f; cap = {}
    h1 = blk.mlp.c_fc.register_forward_hook(lambda m, i, o: cap.__setitem__('xu', (i[0][:, -1], o[:, -1])))
    h2 = lnf.register_forward_hook(lambda m, i, o: cap.__setitem__('h', i[0][:, -1]))
    Um = model.lm_head.weight.T.contiguous(); lw = lnf.weight / lnf.s; lb = lnf.bias
    x = torch.empty(n, 65, dtype=torch.float64); u = torch.empty(n, 256, dtype=torch.float64); h = torch.empty(n, 64, dtype=torch.float64); base = torch.empty(n, dtype=torch.float64); err = 0.; uerr = 0.
    for lo in range(0, n, 256):
        t = tk[lo:lo + 256].to(DEV); lg = model(t[:, :64]).logits[:, -1]; xx, uu = cap['xu']; hh = cap['h']
        lg2 = ((hh - hh.mean(-1, keepdim=True)) * lw + lb) @ Um; err = max(err, float((lg2 - lg).abs().max())); uerr = max(uerr, float((uu - blk.mlp.c_fc(xx)).abs().max()))
        base[lo:lo + 256] = (lg2.logsumexp(-1) - lg2.gather(1, t[:, 64:65])[:, 0]).cpu(); x[lo:lo + 256, :64] = xx.cpu(); x[lo:lo + 256, 64] = 1.; u[lo:lo + 256] = uu.cpu(); h[lo:lo + 256] = hh.cpu()
        if (lo // 256) % 500 == 0: print(f'[{time.time() - t0:5.0f}s] {lo}/{n}', flush=True)
    h1.remove(); h2.remove(); A = blk.mlp.c_proj.weight.T.contiguous()
    sums = dict(x=float(x.sum()), u=float(u.sum()), h=float(h.sum()), base=float(base.sum()), x_abs=float(x.abs().sum()))
    checks = dict(contexts=n, sums=sums, logit_err=err, u_err=uerr, ce_mean=float(base.mean()), ce_first_65498=float(base[:65498].mean()), ce_sd=float(base.std()), ln_f_s=float(lnf.s))
    ref = NL.OUT / 'noln' / 'prepared_big.pt'
    if ref.exists() and os.path.realpath(ref) != os.path.realpath(a.out):
      old = torch.load(str(ref), weights_only=True)                     # same model, same context definition: shared constants must agree exactly
      checks.update(A_err=float((old['A'] - A.cpu()).abs().max()), unembed_err=float((old['unembed'] - Um.cpu()).abs().max()), lnw_err=float((old['ln_weight'] - lw.cpu()).abs().max()),
                  old_ce_mean=float(old['base'].mean()), old_x_rms=float(old['x'][:, :64].square().mean().sqrt()), new_x_rms=float(x[:, :64].square().mean().sqrt()))
    data = dict(x=x, u=u, h=h, y=tk[:, 64].clone(), A=A.double().cpu(), V=torch.eye(64, dtype=torch.float64), lam=torch.ones(64, dtype=torch.float64), unembed=Um.double().cpu(), ln_weight=lw.double().cpu(), ln_bias=lb.double().cpu(),
                eps=0., ln_fixed=1., base=base, g=torch.zeros(n, 64, dtype=torch.float64), q=torch.ones(n, dtype=torch.float64))
    torch.save(data, a.out); json.dump(checks, open(a.out.replace('.pt', '.json'), 'w'), indent=1); print(json.dumps(checks, indent=1)); print('PREP_POOL_DONE', time.time() - t0, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--bytes', type=int, default=0); ap.add_argument('--max', type=int, default=0)
    main(ap.parse_args())
