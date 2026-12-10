"""Jobs for notebook 3 (faithfulness): noisy input fine tuning from saved weights, and a horizon benchmark."""
import os, sys, json, copy, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import spikelab as S
from spikelab import Persistence, ARX

HORIZONS = [1, 5, 10, 20, 30, 50, 100]  # samples ahead, dense (0.1 to 10 ms)
LONG = [200, 500]  # samples ahead, from every LONG_EVERY-th window (20 and 50 ms)
LONG_EVERY = 20


def dataset(job):
    if job.get('data') == 'allen':
        return S.allen_dataset(job['allen_dir'], tuple(job['cfg']['crop']))
    return S.synthetic_dataset()


def held(data):
    return [t for s in S.TESTS if data.get(s) for t in data[s]]


# ---------------------------------------------------------------- spike train distances

def victor_purpura(a, b, q=0.5):
    """Victor and Purpura (1996) distance; q in 1/ms, so moving a spike 2/q ms costs as much as deleting it."""
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1))
    D[:, 0], D[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + q * abs(a[i - 1] - b[j - 1]))
    return float(D[n, m])


def isi_w1(a, b):
    """Wasserstein distance between the ISI distributions (ms); nan if either train has fewer than 2 spikes."""
    ia, ib = np.diff(a), np.diff(b)
    if len(ia) < 1 or len(ib) < 1:
        return np.nan
    qs = np.linspace(0, 1, 101)
    return float(np.mean(np.abs(np.quantile(ia, qs) - np.quantile(ib, qs))))


def faithful_scores(V_true, V_pred, dt=S.DT):
    a, b = S.detect_spikes(V_true, dt), S.detect_spikes(V_pred, dt)
    vp = victor_purpura(a, b) if len(a) + len(b) < 400 else np.nan  # guard against runaway trains (quadratic cost)
    return dict(vp=vp, vp_norm=vp / max(1, len(a)) if np.isfinite(vp) else np.nan, isi_w1=isi_w1(a, b),
                rate_err=abs(len(b) - len(a)) / max(1, len(a)))


def closed_loop_full(model, traces, vs, is_, device, Lw=S.L, keep=False):
    """Closed loop after the warm up: the usual scores plus Victor Purpura and ISI distribution distance."""
    W = S.warm_steps(traces, Lw)
    roll = S.rollout(model, traces, vs, is_, device, Lw=Lw)
    rows = []
    for t, v in zip(traces, roll):
        r = dict(split=t['split'], phenotype=t['phenotype'], amp=t['amp'],
                 rmse=float(np.sqrt(np.mean((v[W:] - t['V'][W:]) ** 2))), **S.spike_scores(t['V'][W:], v[W:]))
        r.update(faithful_scores(t['V'][W:], v[W:]))
        rows.append(r)
    return (rows, roll) if keep else rows


# ---------------------------------------------------------------- fine tuning

def load_base(job, out_dir, device):
    run = json.load(open(os.path.join(out_dir, job['base'] + '.json')))
    net = S.make_model(job['model'])[0]
    net.load_state_dict(torch.load(os.path.join(out_dir, job['base'] + '.pt'), map_location=device))
    return net.to(device), run, S.Scaler(**run['scaler_v']), S.Scaler(**run['scaler_i'])


def val_score(net, data, vs, is_, device):
    """Validation score for picking the epoch: closed loop rate error plus van Rossum (per spike), lower is better."""
    rows = closed_loop_full(net, data['val'], vs, is_, device)
    re = np.nanmean([r['rate_err'] for r in rows])
    vr = np.nanmean([r['vr'] / max(1, r['n_true']) for r in rows])
    one = np.mean([S.error_scores(S.one_step(net, t, vs, is_, device), t['V'][S.L:])['rmse'] for t in data['val']])
    return float(re + vr), float(re), float(one)


def finetune(job, out_dir, device, log):
    """Noisy input fine tuning: Gaussian noise on the V history, clean next V target, from the saved weights.
    The model learns to pull a slightly wrong history back towards the true trajectory, which is what it
    meets in closed loop. Each noise level runs a few epochs; the best (noise, epoch) on validation is kept,
    as long as validation one step RMSE stays within cfg['one_step_slack'] of the base model."""
    cfg = job['cfg']
    S.set_seed(job['seed'])
    data = dataset(job)
    base, run, vs, is_ = load_base(job, out_dir, device)
    X, Y = S.windows(data['train'], vs, is_, cfg['stride'])
    b0, re0, one0 = val_score(base.eval(), data, vs, is_, device)
    hist = [dict(sigma=0.0, epoch=0, score=b0, rate_err=re0, val_rmse=one0)]
    best = (b0, 0.0, 0, copy.deepcopy(base.state_dict()))
    log(f"{job['tag']} base score {b0:.3f} rate err {re0:.2f} val rmse {one0:.3f}")
    for sig in cfg['sigmas']:
        net = copy.deepcopy(base).train()
        opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'])
        z = sig * 2 / (vs.hi - vs.lo)
        for ep in range(1, cfg['epochs'] + 1):
            net.train()
            perm = torch.randperm(len(X))
            for i in range(0, len(X), cfg['bs']):
                b = perm[i:i + cfg['bs']]
                x, y = X[b].to(device), Y[b].to(device)
                x = x.clone()
                x[:, :, 0] += z * torch.randn(x.shape[0], x.shape[1], device=device)
                loss = ((net(x) - y) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            sc, re, one = val_score(net, data, vs, is_, device)
            hist.append(dict(sigma=sig, epoch=ep, score=sc, rate_err=re, val_rmse=one))
            log(f"{job['tag']} sigma {sig} epoch {ep} score {sc:.3f} rate err {re:.2f} val rmse {one:.3f}")
            if sc < best[0] and one <= one0 * (1 + cfg['one_step_slack']):
                best = (sc, sig, ep, copy.deepcopy(net.state_dict()))
    net = S.make_model(job['model'])[0]
    net.load_state_dict(best[3])
    net.to(device).eval()
    torch.save(net.state_dict(), os.path.join(out_dir, job['tag'] + '.pt'))
    ev = S.evaluate(net, data, vs, is_, device, dict(cfg, sigmas=[]))
    return dict(job=job, history=hist, best_sigma=best[1], best_epoch=best[2], best_score=best[0], base_score=b0,
                n_params=S.n_params(net), scaler_v=vs.state(), scaler_i=is_.state(), **ev)


# ---------------------------------------------------------------- horizon benchmark

@torch.no_grad()
def ahead(model, V, I, vs, is_, device, H, keep, every=1, chunk=50000):
    """From each window (every `every`-th), the model runs on its own output for H steps, I known.
    Returns {h: (target index array, predictions in mV)} for h in keep."""
    W = S.trace_windows(V, I, vs, is_)[::every]
    start = np.arange(0, len(V) - S.L, every)[:len(W)]
    Iz = torch.from_numpy(is_.f(I).astype(np.float32)).to(device)
    out = {h: [] for h in keep}
    for a in range(0, len(W), chunk):
        x = torch.from_numpy(W[a:a + chunk]).to(device)
        st = torch.from_numpy(start[a:a + chunk]).to(device)
        ok = torch.ones(len(x), dtype=torch.bool, device=device)
        for h in range(1, H + 1):
            p = model(x)[:, 0].clamp(-1.5, 1.5)
            if h in out:
                out[h].append(p.float().cpu().numpy())
            if h < H:
                idx = (st + S.L + h - 1).clamp(max=len(V) - 1)
                nxt = torch.stack([p, Iz[idx]], 1)[:, None]
                x = torch.cat([x[:, 1:], nxt], 1)
    res = {}
    for h in keep:
        tgt = start + S.L + h - 1
        p = vs.inv(np.concatenate(out[h])) if out[h] else np.zeros(0)
        ok = tgt < len(V)
        res[h] = (tgt[ok], p[ok])
    return res


def model_for(job, data, out_dir, device):
    m = job['model']
    if m in ('ARX', 'Persistence'):
        vs, is_ = S.fit_scalers(data['train'])
        net = Persistence() if m == 'Persistence' else ARX(*S.windows(data['train'], vs, is_, job['cfg']['stride']))
        return net.to(device).eval(), vs, is_
    run = json.load(open(os.path.join(out_dir, job['run'] + '.json')))
    net = S.make_model(m)[0]
    net.load_state_dict(torch.load(os.path.join(out_dir, job['run'] + '.pt'), map_location=device))
    return net.to(device).eval(), S.Scaler(**run['scaler_v']), S.Scaler(**run['scaler_i'])


def horizon(job, out_dir, device, log):
    """Multi horizon accuracy of one model on held out traces: RMSE and spike Gamma of the h step ahead trace
    (every sample predicted from data ending h samples earlier), long horizon RMSE, and closed loop
    spike train distances. Persistence and ARX run through the same code."""
    data = dataset(job)
    net, vs, is_ = model_for(job, data, out_dir, device)
    rows = []
    tests = held(data)[:job['cfg'].get('max_traces')]  # smoke runs keep a few traces
    for t in tests:
        V, I = t['V'], t['I']
        dense = ahead(net, V, I, vs, is_, device, max(HORIZONS), HORIZONS)
        for h, (idx, p) in dense.items():
            full = V.copy()
            full[idx] = p  # the h step ahead trace; the first samples keep the truth
            sc = S.spike_scores(V, full)
            a, b = S.detect_spikes(V), S.detect_spikes(full)
            rows.append(dict(split=t['split'], phenotype=t['phenotype'], amp=t['amp'], h=h,
                             rmse=float(np.sqrt(np.mean((p - V[idx]) ** 2))), gamma=sc['gamma'], jitter=sc['jitter'],
                             gamma_1ms=S.coincidence(a, b, len(V) * S.DT, 1.0), gamma_05ms=S.coincidence(a, b, len(V) * S.DT, 0.5),
                             n_true=sc['n_true'], n_pred=sc['n_pred']))
        far = ahead(net, V, I, vs, is_, device, max(LONG), LONG, every=LONG_EVERY)
        for h, (idx, p) in far.items():
            if len(idx):
                rows.append(dict(split=t['split'], phenotype=t['phenotype'], amp=t['amp'], h=h,
                                 rmse=float(np.sqrt(np.mean((p - V[idx]) ** 2)))))
    cl = closed_loop_full(net, tests, vs, is_, device)
    log(f"{job['tag']} done")
    return dict(job=job, eval_version=S.EVAL_VERSION, horizon=rows, closed_loop=cl)
