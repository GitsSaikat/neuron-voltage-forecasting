"""Jobs for notebook 7 (faithfulness, improved): seed ensembles, short rollout fine tuning, and a simulator ceiling."""
import os, sys, json, copy, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
import spikelab as S
import nb3_tasks as F
import gen_tasks as T

SHORT = [1, 5, 10, 20, 30, 50]  # samples ahead (0.1 to 5 ms), the range the paper claims


def held(data):
    return [t for s in S.TESTS if data.get(s) for t in data[s]]


class Ensemble(nn.Module):
    """Mean of several models that share one scaler; the mean prediction is fed back during rollouts."""
    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x):
        return torch.stack([n(x) for n in self.nets]).mean(0)


def load(m, tag, out_dir, device):
    run = json.load(open(os.path.join(out_dir, tag + '.json')))
    net = S.make_model(m)[0]
    net.load_state_dict(torch.load(os.path.join(out_dir, tag + '.pt'), map_location=device))
    return net.to(device).eval(), S.Scaler(**run['scaler_v']), S.Scaler(**run['scaler_i'])


@torch.no_grad()
def short_horizon(net, traces, vs, is_, device, hs=SHORT):
    """Same scoring as the horizon benchmark of notebook 3, for horizons up to 5 ms."""
    rows = []
    for t in traces:
        V, I = t['V'], t['I']
        for h, (idx, p) in F.ahead(net, V, I, vs, is_, device, max(hs), hs).items():
            full = V.copy()
            full[idx] = p
            sc = S.spike_scores(V, full)
            a, b = S.detect_spikes(V), S.detect_spikes(full)
            rows.append(dict(split=t['split'], phenotype=t['phenotype'], amp=t['amp'], h=h,
                             rmse=float(np.sqrt(np.mean((p - V[idx]) ** 2))), gamma=sc['gamma'], jitter=sc['jitter'],
                             gamma_1ms=S.coincidence(a, b, len(V) * S.DT, 1.0), gamma_05ms=S.coincidence(a, b, len(V) * S.DT, 0.5),
                             n_true=sc['n_true'], n_pred=sc['n_pred']))
    return rows


def ens(job, out_dir, device, log):
    """Seed ensemble of one model and variant, scored on held out traces."""
    data = T.dataset(job)
    nets, vs, is_ = [], None, None
    for tag in job['members']:
        n, vs, is_ = load(job['model'], tag, out_dir, device)
        nets.append(n)
    net = Ensemble(nets).to(device).eval()
    tests = held(data)[:job['cfg'].get('max_traces')]
    rows = short_horizon(net, tests, vs, is_, device)
    cl = F.closed_loop_full(net, tests, vs, is_, device)
    log(f"{job['tag']} done")
    return dict(job=job, eval_version=S.EVAL_VERSION, horizon=rows, closed_loop=cl)


# ---------------------------------------------------------------- short rollout fine tuning

def rollout_set(traces, vs, is_, K, stride, near_ms=1.0):
    """Windows with the next K voltages, currents and a spike weight mask (1 within near_ms of a true spike peak)."""
    X, Yv, Ik, Wk = [], [], [], []
    for t in traces:
        z = np.stack([vs.f(t['V']), is_.f(t['I'])], 1).astype(np.float32)
        near = np.zeros(len(t['V']), np.float32)
        for s in np.round(S.detect_spikes(t['V']) / S.DT).astype(int):
            near[max(0, s - int(near_ms / S.DT)):s + int(near_ms / S.DT) + 1] = 1
        for a in range(0, len(z) - S.L - K, stride):
            X.append(z[a:a + S.L]); Yv.append(z[a + S.L:a + S.L + K, 0]); Ik.append(z[a + S.L:a + S.L + K, 1])
            Wk.append(near[a + S.L:a + S.L + K])
    f = lambda v: torch.from_numpy(np.stack(v))
    return f(X), f(Yv), f(Ik), f(Wk)


def val_gamma(net, data, vs, is_, device, h=30, n=None):
    """Validation score for picking the epoch: Gamma (1 ms) of the 3 ms ahead trace, and one step RMSE."""
    g, r = [], []
    for t in data['val'][:n]:
        (idx, p), = F.ahead(net, t['V'], t['I'], vs, is_, device, h, [h]).values()
        full = t['V'].copy(); full[idx] = p
        gg = S.coincidence(S.detect_spikes(t['V']), S.detect_spikes(full), len(t['V']) * S.DT, 1.0)
        if np.isfinite(gg):
            g.append(gg)
        r.append(S.error_scores(S.one_step(net, t, vs, is_, device), t['V'][S.L:])['rmse'])
    return float(np.mean(g)) if g else 0.0, float(np.mean(r))


def roll(job, out_dir, device, log):
    """Short rollout fine tuning: the model runs on its own output for up to K samples (current known) and every
    step of the rollout is scored against the truth, with extra weight near spikes. K grows over the epochs.
    The best epoch on validation Gamma (3 ms ahead) is kept, as long as validation one step RMSE stays within slack;
    epoch 0 (the start weights) can win."""
    cfg = job['cfg']
    S.set_seed(job['seed'])
    data = T.dataset(job)
    net, vs, is_ = load(job['model'], job['start'], out_dir, device)
    Xs, Ys, Is_, Ws = rollout_set(data['train'], vs, is_, cfg['K'], cfg['stride'])
    g0, r0 = val_gamma(net, data, vs, is_, device, n=cfg.get('max_val'))
    best, hist = (g0, 0, copy.deepcopy(net.state_dict())), [dict(epoch=0, K=0, val_gamma=g0, val_rmse=r0, loss=np.nan)]
    log(f"{job['tag']} start: val Gamma {g0:.3f} one step {r0:.3f} | {len(Xs)} windows")
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'])
    z = cfg['noise'] * 2 / (vs.hi - vs.lo)
    for ep in range(1, cfg['epochs'] + 1):
        K = int(round(cfg['K0'] + (cfg['K'] - cfg['K0']) * (ep - 1) / max(1, cfg['epochs'] - 1)))
        net.train()
        perm, tot = torch.randperm(len(Xs)), 0.0
        for i in range(0, len(Xs), cfg['bs']):
            b = perm[i:i + cfg['bs']]
            x = Xs[b].to(device).clone()
            x[:, :, 0] += z * torch.randn(x.shape[0], x.shape[1], device=device)
            yv, ik, wk = Ys[b, :K].to(device), Is_[b, :K].to(device), Ws[b, :K].to(device)
            loss = 0.0
            for k in range(K):
                p = net(x)[:, 0]
                w = 1 + cfg['spike_weight'] * wk[:, k]
                loss = loss + (w * (p - yv[:, k]) ** 2).mean() / K
                x = torch.cat([x[:, 1:], torch.stack([p, ik[:, k]], 1)[:, None]], 1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        net.eval()
        g, r = val_gamma(net, data, vs, is_, device, n=cfg.get('max_val'))
        hist.append(dict(epoch=ep, K=K, val_gamma=g, val_rmse=r, loss=tot / len(Xs)))
        log(f"{job['tag']} epoch {ep} K {K} loss {tot / len(Xs):.2e} val Gamma {g:.3f} one step {r:.3f}")
        if g > best[0] and r <= r0 * (1 + cfg['slack']):
            best = (g, ep, copy.deepcopy(net.state_dict()))
    net.load_state_dict(best[2])
    net.eval()
    torch.save(net.state_dict(), os.path.join(out_dir, job['tag'] + '.pt'))
    tests = held(data)[:cfg.get('max_traces')]
    rows = short_horizon(net, tests, vs, is_, device)
    cl = F.closed_loop_full(net, tests, vs, is_, device)
    one = [dict(split=t['split'], phenotype=t['phenotype'], amp=t['amp'],
                **S.error_scores(S.one_step(net, t, vs, is_, device), t['V'][S.L:])) for t in tests]
    return dict(job=job, eval_version=S.EVAL_VERSION, history=hist, best_epoch=best[1], best_val_gamma=best[0],
                start_val_gamma=g0, scaler_v=vs.state(), scaler_i=is_.state(), horizon=rows, closed_loop=cl, one_step=one)


# ---------------------------------------------------------------- how fast does the simulator itself lose spike timing

def izh_run(names, I, kick=None, noise=None, rng=None, dt=S.DT):
    P = np.array([S.PHENOTYPES[n] for n in names], float)
    a, b, c, d, v0 = P.T
    N, Tn = I.shape
    v, u = v0.copy(), b * v0
    V = np.empty((N, Tn))
    for k in range(Tn):
        if kick is not None and k == kick[0]:
            v = v + kick[1]
        V[:, k] = v
        Ik = I[:, k] + (noise[:, k] if noise is not None else 0)
        dv = 0.04 * v * v + 5 * v + 140 - u + Ik
        du = a * (b * v - u)
        v, u = v + dt * dv, u + dt * du
        s = v >= 30.0
        v = np.where(s, c, v)
        u = np.where(s, u + d, u)
    return V


def adex_run(names, I, kick=None, noise=None, dt=S.DT):
    P = np.array([T.ADEX[n] for n in names], float)
    C, gL, EL, VT, DT_, a, tw, b, Vr, In = P.T
    N, Tn = I.shape
    h = dt / T.SUB
    v, w = EL.copy(), np.zeros(N)
    V = np.empty((N, Tn))
    for k in range(Tn):
        if kick is not None and k == kick[0]:
            v = v + kick[1]
        V[:, k] = v
        Ik = I[:, k] + (noise[:, k] if noise is not None else 0)
        fired = np.zeros(N, bool)
        for _ in range(T.SUB):
            ex = gL * DT_ * np.exp(np.minimum((v - VT) / DT_, 30.0))
            dv = (-gL * (v - EL) + ex - w + Ik) / C
            dw = (a * (v - EL) - w) / tw
            v, w = v + h * dv, w + h * dw
            s = v >= T.V_CUT
            if s.any():
                fired |= s
                v = np.where(s, Vr, v)
                w = np.where(s, w + b, w)
        V[fired, k] = T.V_PEAK
    return V


def ceiling(kind, kicks, noises, repeats=5, seed=0):
    """Held out traces rerun with a tiny voltage kick at the end of the warm up, or with weak white current noise
    after it (SD as a share of the step current). Spike Gamma (1 ms) of the rerun against the clean run, over the
    whole scored part and in 20 ms bins after the warm up."""
    rng = np.random.default_rng(seed)
    data = S.synthetic_dataset() if kind == 'synth' else T.adex_dataset()
    tests = held(data)
    names = [t['phenotype'] for t in tests]
    I = np.stack([t['I'] for t in tests])
    run = izh_run if kind == 'synth' else adex_run
    W = S.warm_steps(tests)
    clean = run(names, I)
    rows, nb = [], int(20 / S.DT)
    def score(Vp, label, size, r):
        for i, t in enumerate(tests):
            a, b = S.detect_spikes(clean[i, W:]), S.detect_spikes(Vp[i, W:])
            row = dict(perturbation=label, size=size, repeat=r, phenotype=t['phenotype'], amp=t['amp'], split=t['split'],
                       gamma=S.coincidence(a, b, (len(clean[i]) - W) * S.DT, 1.0), rate_err=abs(len(b) - len(a)) / max(1, len(a)))
            for j, st in enumerate(range(W, clean.shape[1] - nb + 1, nb)):
                a2, b2 = S.detect_spikes(clean[i, st:st + nb]), S.detect_spikes(Vp[i, st:st + nb])
                row[f'bin{j}'] = S.coincidence(a2, b2, nb * S.DT, 1.0)
            rows.append(row)
    for kk in kicks:
        for r in range(repeats):
            score(run(names, I, kick=(W, rng.normal(0, kk, len(tests)))), 'voltage kick (mV)', kk, r)
    amp = np.abs(I).max(1, keepdims=True)
    for nz in noises:
        for r in range(repeats):
            noise = rng.normal(0, 1, I.shape) * nz * amp
            noise[:, :W] = 0
            score(run(names, I, noise=noise), 'current noise (share of step)', nz, r)
    return rows
