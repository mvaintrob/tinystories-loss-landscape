"""Independent free energy by annealing between the weight prior and the collapsed posterior.

Path p_lam ∝ exp(-|W|^2/2 - lam S(W)), lam in [0,1]; F = -log E_prior[exp(-S)] = int_0^1 E_lam[S] dlam.
Forward (prior -> posterior): exact prior starts, AIS work W_f = sum dlam S; E[exp(-W_f)] = exp(-F), so mean W_f >= F.
Reverse (posterior -> prior): starts taken from the reference chains, W_r = sum dlam S along the way down;
E[exp(+W_r)] = exp(+F) if the starts are exact posterior draws, so mean W_r <= F.
Step in lam is adaptive, dlam = c / sd(S) with sd smoothed across stages. No Gaussian fit is used anywhere.
"""
import argparse, json, math, time
import torch
import mf as M

DEV = 'cuda'
ROOT = M.ROOT


def main(args):
    pr = M.Problem(args.n, args.beta, args.gamma)
    out = ROOT / args.tag; out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    C = args.chains
    fwd = args.direction == 'forward'
    if fwd:
        w = torch.randn(C, pr.m, pr.D, device=DEV); lam = 0.
    else:
        rs = torch.load(ROOT / args.ref / 'samples.pt')
        B, Sn = rs.shape[:2]
        per = C // B
        idx = torch.linspace(Sn // 4, Sn - 1, per).long()
        w = rs[:, idx].reshape(-1, pr.m, pr.D).double().to(DEV); C = len(w); lam = 1.
        del rs
    work = torch.zeros(C, device=DEV)
    log_eps = math.log(.4 if fwd else .12)
    sd_s = None; rows = []; t0 = time.time(); k = 0
    with torch.no_grad():
        S = pr.collapsed(w)
    while True:
        sd = float(S.std())
        sd_s = sd if sd_s is None else .9 * sd_s + .1 * sd
        dl = args.c / sd_s
        new = min(1., lam + dl) if fwd else max(0., lam - dl)
        work += abs(new - lam) * S
        lam = new
        if (fwd and lam >= 1.) and args.final_steps == 0:
            pass
        U = lambda x, l=lam: .5 * x.square().sum((1, 2)) + l * pr.collapsed(x)
        acc = 0.
        for _ in range(args.hmc):
            eps = math.exp(log_eps) * (.9 + .2 * torch.rand(()).item())
            w, prob, _ = M.hmc_step(U, w, eps, args.leap, 2)
            acc += float(prob.mean()) / args.hmc
            log_eps += .05 * (float(prob.mean()) - .8)
        with torch.no_grad():
            S = pr.collapsed(w)
        rows.append(dict(k=k, lam=lam, S_mean=float(S.mean()), S_sd=float(S.std()), acc=acc, eps=math.exp(log_eps)))
        if k % 100 == 0:
            print(json.dumps(dict(rows[-1], seconds=time.time() - t0, work_mean=float(work.mean()), work_sd=float(work.std()))), flush=True)
            M.save_json(out / 'stages.json', rows)
        k += 1
        if (fwd and lam >= 1.) or (not fwd and lam <= 0.):
            break
    lams = torch.tensor([0. if fwd else 1.] + [r['lam'] for r in rows])
    sm = torch.tensor([r['S_mean'] for r in rows])
    res = dict(direction=args.direction, chains=C, stages=k, seconds=time.time() - t0,
               work_mean=float(work.mean()), work_sd=float(work.std()), work_min=float(work.min()), work_max=float(work.max()),
               work_se=float(work.std() / C ** .5))
    if fwd:
        res['F_ais'] = float(-(torch.logsumexp(-work, 0) - math.log(C)))
        res['final_S_mean'] = float(S.mean())
    else:
        res['F_ais'] = float(torch.logsumexp(work, 0) - math.log(C))
    M.save_json(out / 'result.json', res); M.save_json(out / 'stages.json', rows)
    M.save_pt(out / 'work.pt', dict(work=work.cpu(), final=w.float().cpu()))
    print(json.dumps(res, indent=1)); print('TEMPER_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1024); ap.add_argument('--beta', type=float, default=300.)
    ap.add_argument('--gamma', type=float, default=1000.); ap.add_argument('--seed', type=int, default=31)
    ap.add_argument('--tag', default='temper_fwd'); ap.add_argument('--ref', default='ref')
    ap.add_argument('--direction', choices=['forward', 'reverse'], default='forward')
    ap.add_argument('--chains', type=int, default=32); ap.add_argument('--c', type=float, default=.02)
    ap.add_argument('--hmc', type=int, default=2); ap.add_argument('--leap', type=int, default=8)
    ap.add_argument('--final-steps', type=int, default=0)
    main(ap.parse_args())
