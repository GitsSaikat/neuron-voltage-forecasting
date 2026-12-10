"""Shared code for the spike reconstruction notebooks: simulation, data, models, training, evaluation."""
import os, sys, json, time, glob, subprocess
import numpy as np
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import find_peaks

DT = 0.1  # ms
L = 50
PHENOTYPES = {  # a, b, c, d, v0 (Izhikevich 2003, as in the original notebooks)
    'RS': (0.02, 0.20, -65.0, 8.00, -70.0),
    'IB': (0.02, 0.20, -55.0, 4.00, -70.0),
    'CH': (0.02, 0.20, -50.0, 2.00, -70.0),
    'FS': (0.10, 0.20, -65.0, 2.00, -70.0),
    'TC': (0.02, 0.25, -65.0, 0.05, -87.0),
    'RZ': (0.10, 0.26, -60.0, -1.00, -62.0),
    'LTS': (0.02, 0.25, -65.0, 2.00, -65.0),
}
SPLITS = {'train': [4, 6, 8, 10, 12, 14], 'val': [7, 13], 'test_interp': [5, 9, 11],
          'test_extrap': [17, 20], 'test_far': [25]}
TESTS = ('test_interp', 'test_extrap', 'test_far')
STEP = (20.0, 160.0, 20.0)  # rest, step, rest (ms)
MODELS = ['LSTM', 'GRU', 'RNN', 'StabRNN', 'TCN', 'MLP']
WARM_MS = STEP[0] + 30.0  # closed loop warm up: true V until 30 ms after step onset, so the first spikes are seen
EVAL_VERSION = 2  # 2: closed loop scored after the warm up, ridge ARX
NAMES = {'StabRNN': 'Stabilized RNN'}


# ---------------------------------------------------------------- simulation

def step_current(amp, pre=STEP[0], dur=STEP[1], post=STEP[2], dt=DT):
    n = lambda ms: int(round(ms / dt))
    return np.concatenate([np.zeros(n(pre)), np.full(n(dur), float(amp)), np.zeros(n(post))])


def simulate(names, I, dt=DT):
    """Forward Euler for many neurons at once; same update and recording order as Brian2."""
    P = np.array([PHENOTYPES[n] for n in names], float)
    a, b, c, d, v0 = P.T
    I = np.atleast_2d(I)
    N, T = I.shape
    v, u = v0.copy(), b * v0
    V, U, F = np.empty((N, T)), np.empty((N, T)), np.zeros((N, T), bool)
    for k in range(T):
        V[:, k], U[:, k] = v, u
        dv = 0.04 * v * v + 5 * v + 140 - u + I[:, k]
        du = a * (b * v - u)
        v, u = v + dt * dv, u + dt * du
        s = v >= 30.0
        v = np.where(s, c, v)
        u = np.where(s, u + d, u)
        F[:, k] = s
    return V, U, F


def make_traces(split, amps=None):
    amps = SPLITS[split] if amps is None else amps
    names = [n for _ in amps for n in PHENOTYPES]
    cur = [a for a in amps for _ in PHENOTYPES]
    I = np.stack([step_current(a) for a in cur])
    V, U, F = simulate(names, I)
    return [dict(phenotype=n, amp=a, split=split, I=I[k], V=V[k], U=U[k], spikes=(np.where(F[k])[0] + 1) * DT)
            for k, (n, a) in enumerate(zip(names, cur))]


def synthetic_dataset():
    return {s: make_traces(s) for s in SPLITS}


ALLEN_CROP = (500, 7000)  # step onset minus 50 ms to onset plus 600 ms, 10 kHz
ALLEN_WARM_MS = 80.0  # 50 ms before onset plus 30 ms of the step


def allen_dataset(folder, crop=ALLEN_CROP):
    """Allen Cell Types long square sweeps (V in mV, I in pA, dt 0.1 ms), split by step amplitude per cell."""
    d = np.load(os.path.join(folder, 'allen_sweeps.npz'))
    meta = json.load(open(os.path.join(folder, 'allen_meta.json')))
    ids = {}
    for c in meta['cells']:
        line = c['line'].split('-')[0]
        ids[c['specimen_id']] = f'{line} {sum(k.startswith(line) for k in ids.values()) + 1}'
    out = {s: [] for s in ('train', 'val', 'test_interp', 'test_extrap')}
    a, b = crop
    for k, m in enumerate(meta['traces']):
        V, I = d['V'][k, a:b].astype(np.float64), d['I'][k, a:b].astype(np.float64)
        out[m['split']].append(dict(V=V, I=I, phenotype=ids[m['specimen_id']], line=m['phenotype'], amp=m['amp'],
                                    split=m['split'], specimen=m['specimen_id'], area=m['area'],
                                    cls='excitatory' if m['dendrite'] == 'spiny' else 'inhibitory',
                                    spikes=detect_spikes(V)))
    return out


# ---------------------------------------------------------------- windows

class Scaler:
    def __init__(self, x=None, lo=None, hi=None):
        self.lo = float(np.min(x)) if x is not None else lo
        self.hi = float(np.max(x)) if x is not None else hi

    def f(self, x):
        return 2 * (np.asarray(x) - self.lo) / (self.hi - self.lo) - 1

    def inv(self, z):
        return (np.asarray(z) + 1) / 2 * (self.hi - self.lo) + self.lo

    def state(self):
        return dict(lo=self.lo, hi=self.hi)


def fit_scalers(traces):
    return Scaler(np.concatenate([t['V'] for t in traces])), Scaler(np.concatenate([t['I'] for t in traces]))


def trace_windows(V_in, I, vs, is_, Lw=L):
    z = np.stack([vs.f(V_in), is_.f(I)], 1).astype(np.float32)
    return np.ascontiguousarray(sliding_window_view(z, Lw, axis=0)[:-1].transpose(0, 2, 1))


def windows(traces, vs, is_, stride=1, Lw=L, key_in='V', key_out='V'):
    X, Y = [], []
    for t in traces:
        W = trace_windows(t[key_in], t['I'], vs, is_, Lw)[::stride]
        X.append(W)
        Y.append(vs.f(t[key_out][Lw:])[::stride].astype(np.float32))
    return torch.from_numpy(np.concatenate(X)), torch.from_numpy(np.concatenate(Y))[:, None]


# ---------------------------------------------------------------- models

def mlp_head(h):
    return nn.Sequential(nn.Linear(h, 128), nn.LayerNorm(128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))


class Recurrent(nn.Module):
    def __init__(self, cell='GRU', hidden=256, layers=2, stabilized=False):
        super().__init__()
        self.cell = cell
        self.rnn = getattr(nn, cell)(2, hidden, layers, batch_first=True, dropout=0.2 if layers > 1 else 0.0)
        self.head = mlp_head(hidden)
        if stabilized:
            for n, p in self.rnn.named_parameters():
                nn.init.orthogonal_(p) if n.startswith('weight') else nn.init.zeros_(p)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


class TCN(nn.Module):
    def __init__(self, ch=64, k=3, dil=(1, 2, 4, 8, 16)):
        super().__init__()
        layers, cin = [], 2
        for d in dil:
            layers += [nn.ConstantPad1d(((k - 1) * d, 0), 0.0), nn.Conv1d(cin, ch, k, dilation=d), nn.ReLU()]
            cin = ch
        self.conv = nn.Sequential(*layers)
        self.out = nn.Sequential(nn.Linear(ch, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.out(self.conv(x.transpose(1, 2))[:, :, -1])


class MLP(nn.Module):
    def __init__(self, Lw=L):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(2 * Lw, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                                 nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x)


def make_model(name, hidden=256, layers=2, Lw=L):
    """Returns model, learning rate, clip norm."""
    if name in ('LSTM', 'GRU', 'RNN'):
        return Recurrent(name, hidden, layers), 1e-3, None
    if name == 'StabRNN':  # Algorithm 1: orthogonal weights, zero biases, tanh, clip 0.5, lr 3e-4
        return Recurrent('RNN', hidden, layers, stabilized=True), 3e-4, 0.5
    if name == 'TCN':
        return TCN(), 1e-3, None
    if name == 'MLP':
        return MLP(Lw), 1e-3, None
    raise ValueError(name)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def macs(name, hidden=256, layers=2, Lw=L):
    gates = {'LSTM': 4, 'GRU': 3, 'RNN': 1, 'StabRNN': 1}
    head = hidden * 128 + 128 * 64 + 64
    if name in gates:
        per_step = sum(gates[name] * hidden * ((2 if l == 0 else hidden) + hidden) for l in range(layers))
        return Lw * per_step + head
    if name == 'TCN':
        return Lw * 3 * (2 * 64 + 4 * 64 * 64) + 64 * 64 + 64
    return 2 * Lw * 256 + 256 * 128 + 128


# ---------------------------------------------------------------- training

def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict(model, X, device, bs=8192):
    model.eval()
    out = [model(X[i:i + bs].to(device, non_blocking=True)).float().cpu() for i in range(0, len(X), bs)]
    return torch.cat(out).numpy().ravel()


def fit(name, Xtr, Ytr, Xva, Yva, seed, device, epochs=80, patience=15, bs=64, hidden=256, layers=2, Lw=L, log=None):
    set_seed(seed)
    model, lr, clip = make_model(name, hidden, layers, Lw)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    lossf = nn.MSELoss()
    Xtr, Ytr, Xva, Yva = Xtr.to(device), Ytr.to(device), Xva.to(device), Yva.to(device)
    g = torch.Generator().manual_seed(seed)
    n = len(Xtr)
    best, best_state, bad, hist, t0 = np.inf, None, 0, [], time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=g).to(device)
        tot = torch.zeros((), device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(Xtr[idx]), Ytr[idx])
            loss.backward()
            if clip:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            tot += loss.detach() * len(idx)
        model.eval()
        with torch.no_grad():
            vl = sum(lossf(model(Xva[i:i + 8192]), Yva[i:i + 8192]).item() * len(Xva[i:i + 8192])
                     for i in range(0, len(Xva), 8192)) / len(Xva)
        tl = tot.item() / n
        hist.append(dict(epoch=ep, train_mse=tl, val_mse=vl, seconds=time.time() - t0))
        if log and (ep % 10 == 0 or ep == 1):
            log(f'{name} seed {seed} epoch {ep} train {tl:.2e} val {vl:.2e}')
        if vl < best:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, hist, dict(best_val_mse=best, epochs_run=len(hist), train_seconds=time.time() - t0)


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def one_step(model, t, vs, is_, device, V_in=None, Lw=L):
    X = torch.from_numpy(trace_windows(t['V'] if V_in is None else V_in, t['I'], vs, is_, Lw))
    return vs.inv(predict(model, X, device))


@torch.no_grad()
def rollout(model, traces, vs, is_, device, Lw=L, clamp=1.5, warm_ms=None):
    """Closed loop: true V for the warm up, then the model feeds on its own output; I is always given.
    The warm up runs into the step, so the window holds the cell's own spike and reset shape."""
    model.eval()
    N, T = len(traces), len(traces[0]['V'])
    W = warm_steps(traces, Lw, warm_ms)
    Z = torch.zeros(N, T, 2)
    for k, t in enumerate(traces):
        Z[k, :, 1] = torch.from_numpy(is_.f(t['I']).astype(np.float32))
        Z[k, :W, 0] = torch.from_numpy(vs.f(t['V'][:W]).astype(np.float32))
    Z = Z.to(device)
    for k in range(W, T):
        Z[:, k, 0] = model(Z[:, k - Lw:k]).squeeze(-1).clamp(-clamp, clamp)
    return vs.inv(Z[:, :, 0].float().cpu().numpy())


def detect_spikes(V, dt=DT, height=-10.0, prominence=20.0):
    p, _ = find_peaks(V, height=height, prominence=prominence, distance=max(1, int(1.0 / dt)))
    return p * dt


def match(true_sp, pred_sp, delta=2.0):
    used = np.zeros(len(pred_sp), bool)
    pairs = []
    for s in true_sp:
        if not len(pred_sp):
            break
        dd = np.abs(pred_sp - s)
        dd[used] = np.inf
        j = int(np.argmin(dd))
        if dd[j] <= delta:
            used[j] = True
            pairs.append(pred_sp[j] - s)
    return np.array(pairs)


def coincidence(true_sp, pred_sp, T, delta=2.0):
    """Kistler et al. (1997) coincidence factor; 1 perfect, 0 chance."""
    nd, nm = len(true_sp), len(pred_sp)
    if nd == 0:
        return np.nan
    if nm == 0:
        return 0.0
    nc = len(match(true_sp, pred_sp, delta))
    rate = nm / T
    norm = 1 - 2 * rate * delta
    # a train so dense that chance alone matches every spike carries no timing information: Gamma 0
    return float((nc - 2 * rate * delta * nd) / (0.5 * (nd + nm)) / norm) if norm > 0 else 0.0


def van_rossum(a, b, T, tau=10.0, dt=DT):
    t = np.arange(0, T, dt)

    def conv(sp):
        out = np.zeros_like(t)
        for s in sp:
            m = t >= s
            out[m] += np.exp(-(t[m] - s) / tau)
        return out
    return float(np.sqrt(np.sum((conv(a) - conv(b)) ** 2) * dt / tau))


def invariants(V, dt=DT):
    sp = detect_spikes(V, dt)
    isi = np.diff(sp)
    pk, _ = find_peaks(V, height=-10.0, prominence=20.0, distance=max(1, int(1.0 / dt)))
    troughs = [V[pk[i]:pk[i + 1]].min() for i in range(len(pk) - 1)]
    return dict(n_spikes=len(sp), isi_mean=float(isi.mean()) if len(isi) else np.nan,
                isi_cv=float(isi.std() / isi.mean()) if len(isi) > 1 else np.nan,
                peak_mean=float(V[pk].mean()) if len(pk) else np.nan,
                trough_mean=float(np.mean(troughs)) if troughs else np.nan)


def spike_scores(V_true, V_pred, dt=DT, delta=2.0):
    T = len(V_true) * dt
    a, b = detect_spikes(V_true, dt), detect_spikes(V_pred, dt)
    d = match(a, b, delta)
    it, ip = invariants(V_true, dt), invariants(V_pred, dt)
    return dict(n_true=len(a), n_pred=len(b), count_err=abs(len(a) - len(b)), gamma=coincidence(a, b, T, delta),
                vr=van_rossum(a, b, T, dt=dt), jitter=float(np.mean(np.abs(d))) if len(d) else np.nan,
                isi_true=it['isi_mean'], isi_pred=ip['isi_mean'], isi_cv_true=it['isi_cv'], isi_cv_pred=ip['isi_cv'],
                peak_true=it['peak_mean'], peak_pred=ip['peak_mean'], trough_true=it['trough_mean'],
                trough_pred=ip['trough_mean'],
                latency_err=float(abs(a[0] - b[0])) if len(a) and len(b) else np.nan)


def error_scores(pred, target):
    e = pred - target
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))),
                r2=float(1 - np.sum(e ** 2) / np.sum((target - target.mean()) ** 2)))


def spike_triggered_error(err, V, dt=DT, before=50, after=100):
    """Mean absolute one step error around true spikes (samples)."""
    pk = np.round(detect_spikes(V, dt) / dt).astype(int)
    rows = [np.abs(err[p - before:p + after]) for p in pk if p - before >= 0 and p + after <= len(err)]
    return np.mean(rows, 0) if rows else None


# ---------------------------------------------------------------- anomalies and the trust gate

ANOMALIES = {
    'spike_drop': 'a real spike removed',
    'spike_insert': 'a spike added where none occurred',
    'amp_scale': 'one spike shrunk to 40% of its height',
    'flatline': 'signal held constant for 5 ms',
    'drift': 'smooth 15 mV baseline bump over 20 ms',
    'noise_burst': 'Gaussian noise burst, SD 8 mV for 5 ms',
}


def inject(V, kinds, rng, lo, hi, dt=DT, scale=1.0):
    """Puts each anomaly kind at its own place; returns observed V and a label per sample."""
    V = V.copy()
    lab = np.array([''] * len(V), dtype=object)
    taken = np.zeros(len(V), bool)
    peaks = np.round(detect_spikes(V, dt) / dt).astype(int)
    w0, w1 = int(1.5 / dt), int(2.5 / dt)
    tmpl = None
    if len(peaks) and peaks[0] - w0 >= 0 and peaks[0] + w1 < len(V):
        tmpl = V[peaks[0] - w0:peaks[0] + w1] - V[peaks[0] - w0]
    for kind in kinds:
        ok = False
        for _ in range(300):
            if kind in ('spike_drop', 'amp_scale'):
                cand = [p for p in peaks if lo <= p <= hi and not taken[max(p - 2 * w0, 0):p + 3 * w1].any()]
                if not cand:
                    break
                p = int(rng.choice(cand))
                a, b = p - w0, p + w1
            else:
                ln = {'spike_insert': w0 + w1, 'flatline': int(5 / dt), 'drift': int(20 / dt),
                      'noise_burst': int(5 / dt)}[kind]
                a = int(rng.integers(lo, max(lo + 1, hi - ln)))
                b = a + ln
                if kind == 'spike_insert' and (tmpl is None or np.any(np.abs(peaks - a) < int(6 / dt))):
                    continue
            if taken[max(a - int(3 / dt), 0):b + int(3 / dt)].any():
                continue
            ok = True
            break
        if not ok:
            continue
        if kind == 'spike_drop':
            V[a:b] = np.linspace(V[a], V[b], b - a)
        elif kind == 'amp_scale':
            base = V[a]
            V[p - 5:p + 6] = base + (1 - 0.6 * scale) * (V[p - 5:p + 6] - base)
        elif kind == 'spike_insert':
            V[a:b] = V[a:b] + scale * tmpl
        elif kind == 'flatline':
            V[a:b] = V[a]
        elif kind == 'drift':
            V[a:b] += 15.0 * scale * np.sin(np.pi * np.linspace(0, 1, b - a))
        elif kind == 'noise_burst':
            V[a:b] += rng.normal(0, 8.0 * scale, b - a)
        lab[a:b] = kind
        taken[a:b] = True
    return V, lab


def causal_max(r, w=10):
    pad = np.concatenate([np.full(w, r[0]), r])
    return sliding_window_view(pad, w + 1).max(1)



# ---------------------------------------------------------------- gates, read out correctly

def gate_trace(rnn, x):
    """Gate activations of a multi layer LSTM or GRU.

    Layer 1 reads the input window and every later layer reads the hidden sequence of the layer below,
    exactly as nn.LSTM and nn.GRU do. Returns ({layer: {gate: (B, T, H)}}, last layer hidden sequence)."""
    lstm = isinstance(rnn, nn.LSTM)
    B, T, _ = x.shape
    H = rnn.hidden_size
    inp, out = x, {}
    for l in range(rnn.num_layers):
        Wi, Wh = getattr(rnn, f'weight_ih_l{l}'), getattr(rnn, f'weight_hh_l{l}')
        bi, bh = getattr(rnn, f'bias_ih_l{l}'), getattr(rnn, f'bias_hh_l{l}')
        h = x.new_zeros(B, H)
        c = x.new_zeros(B, H)
        keys = 'ifgo' if lstm else 'rzn'
        G = {k: [] for k in keys}
        hs = []
        for t in range(T):
            gi, gh = inp[:, t] @ Wi.T + bi, h @ Wh.T + bh
            if lstm:
                i, f, g, o = (gi + gh).chunk(4, 1)
                i, f, g, o = torch.sigmoid(i), torch.sigmoid(f), torch.tanh(g), torch.sigmoid(o)
                c = f * c + i * g
                h = o * torch.tanh(c)
                vals = (i, f, g, o)
            else:
                ir, iz, inn = gi.chunk(3, 1)
                hr, hz, hn = gh.chunk(3, 1)
                r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
                n = torch.tanh(inn + r * hn)
                h = (1 - z) * n + z * h
                vals = (r, z, n)
            for k, v in zip(keys, vals):
                G[k].append(v)
            hs.append(h)
        out[l + 1] = {k: torch.stack(v, 1) for k, v in G.items()}
        inp = torch.stack(hs, 1)
    return out, inp


@torch.no_grad()
def gate_check(model, x):
    """Largest difference between the recomputed hidden sequence and PyTorch's own."""
    model.eval()
    ref, _ = model.rnn(x)
    _, mine = gate_trace(model.rnn, x)
    return float((ref - mine).abs().max())

# ---------------------------------------------------------------- baselines and shared jobs

class Persistence(nn.Module):
    def forward(self, x):
        return x[:, -1, :1]


class ARX(nn.Module):
    """Linear autoregressive model on the same (V, I) window, fitted by ridge least squares.
    Under a step current the 50 current lags are almost identical (rank deficient), and a plain
    least squares fit returns huge, cancelling weights; a small ridge keeps the fit stable."""
    def __init__(self, X=None, Y=None, Lw=L, ridge=1e-6):
        super().__init__()
        self.lin = nn.Linear(2 * Lw, 1)
        if X is not None:
            A = X.reshape(len(X), -1).double().cpu()
            y = Y.double().cpu().reshape(-1, 1)
            mu, ym = A.mean(0), y.mean()
            Ac = A - mu
            G = Ac.T @ Ac
            lam = ridge * torch.trace(G) / G.shape[0]
            w = torch.linalg.solve(G + lam * torch.eye(G.shape[0], dtype=G.dtype), Ac.T @ (y - ym))
            b = ym - mu @ w
            with torch.no_grad():
                self.lin.weight.copy_(w.T.float())
                self.lin.bias.copy_(b.float().reshape(1))

    def forward(self, x):
        return self.lin(x.reshape(len(x), -1))


def warm_steps(traces, Lw=L, warm_ms=None):
    if warm_ms is None:
        warm_ms = ALLEN_WARM_MS if 'specimen' in traces[0] else WARM_MS
    return max(Lw, int(round(warm_ms / DT)))


def closed_loop_rows(model, traces, vs, is_, device, Lw=L, warm_ms=None):
    """Closed loop scores after the warm up only, so the copied true samples never count."""
    W = warm_steps(traces, Lw, warm_ms)
    rows = []
    for t, v in zip(traces, rollout(model, traces, vs, is_, device, Lw=Lw, warm_ms=warm_ms)):
        rows.append(dict(split=t['split'], phenotype=t['phenotype'], amp=t['amp'],
                         rmse=float(np.sqrt(np.mean((v[W:] - t['V'][W:]) ** 2))), **spike_scores(t['V'][W:], v[W:])))
    return rows


def evaluate(model, data, vs, is_, device, cfg):
    res = dict(one_step=[], closed_loop=[], noise=[], ste={})
    tests = tuple(s for s in TESTS if data.get(s))
    for split in ('val',) + tests:
        for t in data[split]:
            pred = one_step(model, t, vs, is_, device)
            full = np.r_[t['V'][:L], pred]
            res['one_step'].append(dict(split=split, phenotype=t['phenotype'], amp=t['amp'],
                                        **error_scores(pred, t['V'][L:]), **spike_scores(t['V'], full)))
            if split == 'test_interp':
                prof = spike_triggered_error(np.r_[np.zeros(L), pred - t['V'][L:]], t['V'])
                if prof is not None:
                    res['ste'].setdefault(t['phenotype'], []).append(prof.tolist())
    allt = [t for s in ('train', 'val') + tests for t in data[s]]
    res['closed_loop'] = closed_loop_rows(model, allt, vs, is_, device, warm_ms=cfg.get('warm_ms'))
    res['eval_version'] = EVAL_VERSION
    for k, sig in enumerate(cfg.get('sigmas', [])):
        rng = np.random.default_rng(100 + k)
        for t in data['test_interp']:
            Vn = t['V'] + rng.normal(0, sig, len(t['V']))
            pred = one_step(model, t, vs, is_, device, V_in=Vn)
            full = np.r_[t['V'][:L], pred]
            sc = spike_scores(t['V'], full)
            res['noise'].append(dict(sigma=sig, phenotype=t['phenotype'], amp=t['amp'],
                                     rmse=error_scores(pred, t['V'][L:])['rmse'], gamma=sc['gamma'],
                                     jitter=sc['jitter'], count_err=sc['count_err']))
    return res


def synth(job, out_dir, device, log):
    cfg = job['cfg']
    data = synthetic_dataset()
    vs, is_ = fit_scalers(data['train'])
    Xtr, Ytr = windows(data['train'], vs, is_, cfg['stride'])
    Xva, Yva = windows(data['val'], vs, is_, cfg['stride_val'])
    model, hist, info = fit(job['model'], Xtr, Ytr, Xva, Yva, job['seed'], device, cfg['epochs'],
                              cfg['patience'], bs=cfg.get('bs', 64), log=log)
    torch.save(model.state_dict(), os.path.join(out_dir, job['tag'] + '.pt'))
    res = dict(job=job, history=hist, n_params=n_params(model), scaler_v=vs.state(), scaler_i=is_.state(), **info)
    res.update(evaluate(model, data, vs, is_, device, cfg))
    return res


def baseline(job, out_dir, device, log):
    cfg = job['cfg']
    data = synthetic_dataset()
    vs, is_ = fit_scalers(data['train'])
    if job['model'] == 'Persistence':
        model = Persistence()
    else:
        Xtr, Ytr = windows(data['train'], vs, is_, cfg['stride'])
        model = ARX(Xtr, Ytr)
    model.to(device).eval()
    torch.save(model.state_dict(), os.path.join(out_dir, job['tag'] + '.pt'))
    res = dict(job=job, history=[], n_params=n_params(model), scaler_v=vs.state(), scaler_i=is_.state())
    res.update(evaluate(model, data, vs, is_, device, cfg))
    return res


# ---------------------------------------------------------------- refresh of runs from an earlier version

def refresh_runs(runs_dir, device, allen_dir=None, crop=ALLEN_CROP):
    """Brings runs copied from an earlier notebook version up to EVAL_VERSION without retraining.
    Learned models: closed loop rescored from the saved weights. ARX and persistence runs, and ARX gate runs:
    removed, so the job list refits them (seconds). Everything else is only stamped."""
    cache, n_re, n_rm = {}, 0, 0
    def data_for(kind):
        if kind not in cache:
            cache[kind] = allen_dataset(allen_dir, crop) if kind == 'allen' else synthetic_dataset()
        return cache[kind]
    for f in sorted(glob.glob(os.path.join(runs_dir, '*.json'))):
        base = os.path.basename(f)
        if base.startswith('jobs_'):
            continue
        r = json.load(open(f))
        if not isinstance(r, dict) or 'job' not in r or r.get('eval_version', 1) >= EVAL_VERSION:
            continue
        job = r['job']
        task, m, stem = job.get('task'), job.get('model', job.get('detector')), f[:-5]
        if m in ('ARX', 'Persistence') and task != 'gate' or task == 'gate' and m == 'ARX':
            for ext in ('.json', '.pt', '_scores.npz'):
                if os.path.exists(stem + ext):
                    os.remove(stem + ext)
            n_rm += 1
            continue
        if task in ('synth', 'allen', 'ablate') and m in MODELS and os.path.exists(stem + '.pt'):
            kind = 'allen' if task == 'allen' else 'synth'
            if kind == 'allen' and allen_dir is None:
                continue
            Lw = job.get('L', L)
            net = make_model(m, job.get('hidden', 256), job.get('layers', 2), Lw)[0]
            net.load_state_dict(torch.load(stem + '.pt', map_location=device))
            net.to(device).eval()
            vs, is_ = Scaler(**r['scaler_v']), Scaler(**r['scaler_i'])
            data = data_for(kind)
            if task == 'ablate':
                traces = data['test_interp']
            else:
                traces = [t for s in ('train', 'val') + TESTS if data.get(s) for t in data[s]]
            r['closed_loop'] = closed_loop_rows(net, traces, vs, is_, device, Lw=Lw)
            n_re += 1
        r['eval_version'] = EVAL_VERSION
        save_json(r, f)
    print(f'refresh: {n_re} runs rescored in closed loop, {n_rm} baseline runs removed for a refit')


# ---------------------------------------------------------------- jobs and workers

def save_json(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    os.replace(tmp, path)


def launch(jobs, out_dir, script, n_gpus, per_gpu=2, cpu_workers=2, poll=20, quiet=False):
    """Runs jobs in background worker processes, two per GPU by default, and waits.

    Each job writes <out_dir>/<tag>.json when done, so a rerun skips finished work."""
    os.makedirs(out_dir, exist_ok=True)
    todo = [j for j in jobs if not os.path.exists(os.path.join(out_dir, j['tag'] + '.json'))]
    if not todo:
        print(f'{len(jobs)} jobs already done')
        return
    jf = os.path.join(out_dir, f'jobs_{int(time.time())}.json')
    save_json(todo, jf)
    slots = [(str(g), k) for g in range(n_gpus) for k in range(per_gpu)] or [('', k) for k in range(cpu_workers)]
    slots = slots[:max(1, len(todo))]
    procs = []
    for wid, (gpu, _) in enumerate(slots):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS='1')
        logf = open(os.path.join(out_dir, f'worker{wid}.log'), 'a')
        procs.append(subprocess.Popen([sys.executable, script, 'worker', jf, out_dir, str(wid)], env=env,
                                      stdout=logf, stderr=subprocess.STDOUT))
    t0, last = time.time(), -1
    while any(p.poll() is None for p in procs):
        time.sleep(poll)
        done = sum(os.path.exists(os.path.join(out_dir, j['tag'] + '.json')) for j in todo)
        if done != last and not quiet:
            print(f'{done}/{len(todo)} done, {(time.time() - t0) / 60:.1f} min')
            last = done
    failed = [j['tag'] for j in todo if not os.path.exists(os.path.join(out_dir, j['tag'] + '.json'))]
    print(f'finished in {(time.time() - t0) / 60:.1f} min' + (f', failed: {failed}' if failed else ''))
    if failed:
        print('see worker logs in', out_dir)


def claim(out_dir, tag):
    try:
        fd = os.open(os.path.join(out_dir, tag + '.lock'), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
        return True
    except FileExistsError:
        return False


def worker(job_file, out_dir, wid):
    import importlib.util
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    jobs = json.load(open(job_file))
    spec = importlib.util.spec_from_file_location('tasks', jobs[0]['tasks'])
    tasks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tasks)
    log = lambda m: print(time.strftime('%H:%M:%S'), m, flush=True)
    for job in jobs:
        out = os.path.join(out_dir, job['tag'] + '.json')
        if os.path.exists(out) or not claim(out_dir, job['tag']):
            continue
        try:
            log(f'start {job["tag"]}')
            t0 = time.time()
            res = getattr(tasks, job['task'])(job, out_dir, device, log)
            res['job_seconds'] = time.time() - t0
            save_json(res, out)
            log(f'done {job["tag"]}')
        except Exception as e:
            import traceback
            log(f'error {job["tag"]}: {e}\n{traceback.format_exc()}')
            os.remove(os.path.join(out_dir, job['tag'] + '.lock'))


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'worker':
    worker(sys.argv[2], sys.argv[3], int(sys.argv[4]))
