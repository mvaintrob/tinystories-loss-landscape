"""Remove LayerNorm from TinyStories-1M by fine-tuning (after Heimersheim 2024, "You can remove GPT2's LayerNorm by fine-tuning").

Every LayerNorm y = (x - mean x) / std(x) * w + b is replaced by y = (x - mean x) / s * w + b with a fixed scalar s (the average std
over data), which is affine in x. Removal is gradual: the divisor is (1 - alpha) std(x) + alpha s, with alpha ramped 0 -> 1 group by
group (ln_2 of all blocks, then ln_1, then ln_f) while fine-tuning on TinyStories. s tracks a running mean of std(x) until its ramp ends.

  finetune : fine-tune (with --keep-ln: same schedule with LayerNorm left in, as a control) and save the model.
  prep     : last-MLP features on the same 3,072 story contexts as the original prepared.pt, in the format mf.py reads.
"""
import argparse, json, math, os, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault('HF_HOME', '/workspace/.hf_home')
OUT = Path('/workspace/ts_noln_20261207')
FEATS = Path('/workspace/ts_sampling_stability_20261202/data/features.pt')
MODEL = 'roneneldan/TinyStories-1M'
DEV = 'cuda'


class SoftLN(nn.Module):
    def __init__(self, ln):
        super().__init__()
        self.weight, self.bias, self.eps = ln.weight, ln.bias, ln.eps
        self.register_buffer('s', torch.ones(())); self.register_buffer('alpha', torch.zeros(())); self.register_buffer('seen', torch.zeros(()))

    def forward(self, x):
        xc = x - x.mean(-1, keepdim=True)
        if float(self.alpha) >= 1.:
            return xc / self.s * self.weight + self.bias
        std = (xc.square().mean(-1, keepdim=True) + self.eps).sqrt()
        if self.training:
            with torch.no_grad():
                m = std.mean().to(self.s.dtype)
                self.s.copy_(m if float(self.seen) == 0 else .98 * self.s + .02 * m); self.seen.fill_(1.)
        return xc / ((1 - self.alpha) * std + self.alpha * self.s) * self.weight + self.bias


def load_model(path=None):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(MODEL)
    groups = dict(ln_2=[], ln_1=[], ln_f=[])
    for blk in model.transformer.h:
        blk.ln_1 = SoftLN(blk.ln_1); blk.ln_2 = SoftLN(blk.ln_2); groups['ln_1'].append(blk.ln_1); groups['ln_2'].append(blk.ln_2)
    model.transformer.ln_f = SoftLN(model.transformer.ln_f); groups['ln_f'].append(model.transformer.ln_f)
    if path:
        model.load_state_dict(torch.load(path, map_location='cpu'))
    return model.to(DEV), groups


def tokens(split, nbytes, length):
    """Story-start windows (stories shorter than `length` are dropped), cached."""
    cache = OUT / f'tok_{split}_{nbytes}_{length}.pt'
    if cache.exists():
        return torch.load(cache)
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    path = hf_hub_download('roneneldan/TinyStories', f'TinyStories-{split}.txt', repo_type='dataset')
    with open(path, encoding='utf-8', errors='ignore') as f:
        text = f.read(nbytes)
    stories = [s.strip() for s in text.split('<|endoftext|>')][:-1]
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = []
    for lo in range(0, len(stories), 4096):
        for ids in tok(['\n' + s for s in stories[lo:lo + 4096]])['input_ids']:
            if len(ids) >= length:
                rows.append(ids[:length])
    t = torch.tensor(rows); torch.save(t, cache); return t


@torch.no_grad()
def evaluate(model, val, feats):
    model.eval(); tot = 0.; cnt = 0
    for lo in range(0, len(val), 256):
        x = val[lo:lo + 256].to(DEV); lg = model(x).logits
        tot += float(F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction='sum')); cnt += x[:, 1:].numel()
    ce = []
    for lo in range(0, len(feats), 512):
        x = feats[lo:lo + 512].to(DEV); lg = model(x[:, :64]).logits[:, -1]
        ce.append(F.cross_entropy(lg, x[:, 64], reduction='none'))
    ce = torch.cat(ce); model.train()
    return dict(val_loss=tot / cnt, ctx_train_1024=float(ce[:1024].mean()), ctx_held_2048=float(ce[16384:18432].mean()), ctx_all=float(ce.mean()))


def cmd_finetune(args):
    out = OUT / args.tag; out.mkdir(parents=True, exist_ok=True); torch.manual_seed(args.seed)
    train = tokens('train', args.train_bytes, args.length); val = tokens('valid', 20_000_000, args.length)[:4096]
    feats = torch.load(FEATS, weights_only=True)['tokens']
    model, groups = load_model(); model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.)
    order = ['ln_2', 'ln_1', 'ln_f']; hist = []; t0 = time.time()
    row = dict(step=0, **evaluate(model, val, feats)); print(json.dumps(row), flush=True); hist.append(row)
    for step in range(1, args.steps + 1):
        if not args.keep_ln:
            for gi, g in enumerate(order):
                a = min(1., max(0., (step - args.start - gi * args.ramp) / args.ramp))
                for ln in groups[g]:
                    ln.alpha.fill_(a)
        lr = args.lr * min(1., step / 100) * (.5 + .5 * math.cos(math.pi * max(0, step - args.hold) / max(1, args.steps - args.hold)))
        for pg in opt.param_groups:
            pg['lr'] = lr
        x = train[torch.randint(len(train), (args.batch,))].to(DEV)
        lg = model(x).logits
        loss = F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step()
        if step % args.eval == 0 or step == args.steps:
            row = dict(step=step, train_loss=float(loss), lr=lr, alpha={g: float(groups[g][0].alpha) for g in order},
                       s={g: [round(float(l.s), 4) for l in groups[g]] for g in order}, seconds=time.time() - t0, **evaluate(model, val, feats))
            print(json.dumps(row), flush=True); hist.append(row); (out / 'history.json').write_text(json.dumps(hist, indent=1))
    torch.save(model.state_dict(), out / 'model.pt'); print('FT_DONE', flush=True)


@torch.no_grad()
def cmd_prep(args):
    out = OUT / args.tag; model, groups = load_model(out / 'model.pt'); model = model.double().eval()
    assert all(float(l.alpha) >= 1. for g in groups.values() for l in g), 'LayerNorm not fully removed'
    f = torch.load(FEATS, weights_only=True); ix = torch.arange(len(f['tokens'])) if args.all else torch.cat([torch.arange(1024), torch.arange(16384, 18432)]); tk = f['tokens'][ix]
    name = 'prepared_all' if args.all else 'prepared'
    if args.extra:                                   # the 16,384 training contexts, then new story starts from the end of the training file
        new = tokens('train', args.train_bytes, args.length)[-args.extra:, :65]
        old = set(map(tuple, f['tokens'][:16384].tolist())); keep = torch.tensor([tuple(r) not in old for r in new.tolist()])
        print('extra contexts', len(new), 'duplicates of existing dropped', int((~keep).sum()), flush=True)
        tk = torch.cat([f['tokens'][:16384], new[keep]]); name = 'prepared_big'
    blk = model.transformer.h[-1]; lnf = model.transformer.ln_f; cap = {}
    h1 = blk.mlp.c_fc.register_forward_hook(lambda m, i, o: cap.__setitem__('xu', (i[0][:, -1], o[:, -1])))
    h2 = lnf.register_forward_hook(lambda m, i, o: cap.__setitem__('h', i[0][:, -1]))
    xs, us, hs, lgs = [], [], [], []
    for lo in range(0, len(tk), 32):
        lg = model(tk[lo:lo + 32, :64].to(DEV)).logits[:, -1].clone()                # clone: a view would keep every position's logits alive
        xs.append(cap['xu'][0].clone()); us.append(cap['xu'][1].clone()); hs.append(cap['h'].clone()); lgs.append(lg)
    h1.remove(); h2.remove()
    x, u, h, lg = map(torch.cat, (xs, us, hs, lgs)); y = tk[:, 64].to(DEV)
    A = blk.mlp.c_proj.weight.T.contiguous(); Um = model.lm_head.weight.T.contiguous()
    lw = lnf.weight / lnf.s; lb = lnf.bias
    lg2 = ((h - h.mean(-1, keepdim=True)) * lw + lb) @ Um
    base = lg2.logsumexp(-1) - lg2.gather(1, y[:, None])[:, 0]
    # the last MLP's contribution to h is exactly gelu(u) A + c_proj.bias: check by removing it and adding it back
    phi = F.gelu(u, approximate='tanh')
    checks = dict(contexts=len(tk), logit_err=float((lg2 - lg).abs().max()), u_err=float((u - blk.mlp.c_fc(x)).abs().max()),
                  ce_train_1024=float(base[:1024].mean()), ce_rest=float(base[1024:].mean()),
                  mlp_out_norm=float((phi @ A).norm(dim=-1).mean()), h_centered_norm=float((h - h.mean(-1, keepdim=True)).norm(dim=-1).mean()),
                  ln_f_s=float(lnf.s))
    n = len(tk); one = torch.ones(n, 1, device=DEV)
    data = dict(x=torch.cat([x, one], 1), u=u, h=h, y=y, A=A, V=torch.eye(64, device=DEV), lam=torch.ones(64, device=DEV), unembed=Um,
                ln_weight=lw, ln_bias=lb, eps=0., ln_fixed=1., base=base, g=torch.zeros(n, 64, device=DEV), q=torch.ones(n, device=DEV))
    torch.save({k: (v.detach().double().cpu() if torch.is_tensor(v) and v.is_floating_point() else (v.cpu() if torch.is_tensor(v) else v))
                for k, v in data.items()}, out / (name + '.pt'))
    (out / (name.replace('prepared', 'prep') + '.json')).write_text(json.dumps(checks, indent=1)); print(json.dumps(checks, indent=1)); print('PREP_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--tag', default='noln'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=8000); ap.add_argument('--batch', type=int, default=256); ap.add_argument('--length', type=int, default=128)
    ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--start', type=int, default=300); ap.add_argument('--ramp', type=int, default=1200)
    ap.add_argument('--hold', type=int, default=5000); ap.add_argument('--eval', type=int, default=250); ap.add_argument('--keep-ln', action='store_true')
    ap.add_argument('--train-bytes', type=int, default=600_000_000); ap.add_argument('--all', action='store_true'); ap.add_argument('--extra', type=int, default=0)   # prep: all 18,432 contexts (16,384 train first, in order)
    args = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    dict(finetune=cmd_finetune, prep=cmd_prep)[args.cmd](args)
