"""Generality jobs: a second simulator (AdEx) and a second real data set (mouse motor cortex patch-seq).
Training is new; the trust gate, fine tuning and horizon jobs are the ones of notebooks 2 and 3, fed these data."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import spikelab as S
import nb2_tasks as G
import nb3_tasks as F
from spikelab import Persistence, ARX

# ---------------------------------------------------------------- AdEx simulator

# Naud et al. (2008), Table 1 and Fig. 4: C pF, gL nS, EL mV, VT mV, DeltaT mV, a nS, tau_w ms, b pA, Vr mV, I pA.
# Panels f (delayed regular bursting) and g (transient) are left out: with the published values they stay silent
# or fire tonically under our 160 ms step, so they would not show the pattern they are named after.
ADEX = {
    'Tonic': (200, 10, -70, -50, 2, 2, 30, 0, -58, 500),
    'Adapting': (200, 12, -70, -50, 2, 2, 300, 60, -58, 500),
    'Init. burst': (130, 18, -58, -50, 2, 4, 150, 120, -50, 400),
    'Bursting': (200, 10, -58, -50, 2, 2, 120, 100, -46, 210),
    'Delayed acc.': (200, 12, -70, -50, 2, -10, 300, 0, -58, 300),
    'Irregular': (100, 12, -60, -50, 2, -11, 130, 30, -48, 160),
}
V_CUT, V_PEAK, SUB = 0.0, 20.0, 10  # spike cut off and drawn peak (mV); 10 Euler substeps per 0.1 ms sample


def adex_sim(names, amps, dt=S.DT):
    """Step current (in units of each pattern's nominal current / 10) for many neurons at once.
    The sample in which a spike fires shows V_PEAK, the next one the reset, as in the Izhikevich traces."""
    P = np.array([ADEX[n] for n in names], float)
    C, gL, EL, VT, DT_, a, tw, b, Vr, In = P.T
    I = np.stack([S.step_current(1.0) for _ in names]) * (In * np.asarray(amps, float) / 10)[:, None]
    N, T = I.shape
    h = dt / SUB
    v, w = EL.copy(), np.zeros(N)
    V, F_ = np.empty((N, T)), np.zeros((N, T), bool)
    for k in range(T):
        V[:, k] = v
        for _ in range(SUB):
            ex = gL * DT_ * np.exp(np.minimum((v - VT) / DT_, 30.0))
            dv = (-gL * (v - EL) + ex - w + I[:, k]) / C
            dw = (a * (v - EL) - w) / tw
            v, w = v + h * dv, w + h * dw
            s = v >= V_CUT
            if s.any():
                F_[s, k] = True
                v = np.where(s, Vr, v)
                w = np.where(s, w + b, w)
        V[F_[:, k], k] = V_PEAK
    return V, I, F_


def adex_traces(split, amps=None):
    amps = S.SPLITS[split] if amps is None else amps
    names = [n for _ in amps for n in ADEX]
    cur = [a for a in amps for _ in ADEX]
    V, I, F_ = adex_sim(names, cur)
    return [dict(phenotype=n, amp=a, split=split, I=I[k], V=V[k], spikes=np.where(F_[k])[0] * S.DT)
            for k, (n, a) in enumerate(zip(names, cur))]


_CACHE = {}


def adex_dataset():
    if 'adex' not in _CACHE:
        _CACHE['adex'] = {s: adex_traces(s) for s in S.SPLITS}
    return {s: [dict(t) for t in v] for s, v in _CACHE['adex'].items()}


# ---------------------------------------------------------------- motor cortex recordings

M1_CROP = (500, 7000)  # 50 ms before onset to 600 ms after (the end of the step), 10 kHz


def m1_dataset(folder, crop=M1_CROP):
    """Scala et al. (2021) mouse M1 patch-seq sweeps, V mV, I pA, 10 kHz, split by step amplitude per cell."""
    d = np.load(os.path.join(folder, 'm1_sweeps.npz'))
    meta = json.load(open(os.path.join(folder, 'm1_meta.json')))
    ids = {}
    for c in meta['cells']:
        ids[c['specimen_id']] = f"{c['line']} {sum(v.startswith(c['line'] + ' ') for v in ids.values()) + 1}"
    out = {s: [] for s in ('train', 'val', 'test_interp', 'test_extrap')}
    a, b = crop
    for k, m in enumerate(meta['traces']):
        V, I = d['V'][k, a:b].astype(np.float64), d['I'][k, a:b].astype(np.float64)
        out[m['split']].append(dict(V=V, I=I, phenotype=ids[m['specimen_id']], line=m['family'], amp=m['amp'],
                                    split=m['split'], specimen=m['specimen_id'], area=m['area'], rna_type=m['rna_type'],
                                    cls='excitatory' if m['dendrite'] == 'spiny' else 'inhibitory',
                                    spikes=S.detect_spikes(V)))
    return out


def dataset(job):
    if job.get('data') == 'synth':
        return S.synthetic_dataset()
    if job.get('data') == 'm1':
        return m1_dataset(job['m1_dir'], tuple(job['cfg']['crop']))
    if job.get('data') == 'allen':
        return S.allen_dataset(job['allen_dir'], tuple(job['cfg']['crop']))
    return adex_dataset()


G.dataset = F.dataset = dataset  # the gate, fine tuning and horizon jobs now read these data


# ---------------------------------------------------------------- jobs

def train(job, out_dir, device, log):
    """One model (or baseline) on one data set, scored like the Izhikevich and Allen runs."""
    cfg, m = job['cfg'], job['model']
    data = dataset(job)
    vs, is_ = S.fit_scalers(data['train'])
    if m in ('ARX', 'Persistence'):
        model = Persistence() if m == 'Persistence' else ARX(*S.windows(data['train'], vs, is_, cfg['stride']))
        model.to(device).eval()
        hist, info = [], {}
    else:
        Xtr, Ytr = S.windows(data['train'], vs, is_, cfg['stride'])
        Xva, Yva = S.windows(data['val'], vs, is_, cfg['stride_val'])
        model, hist, info = S.fit(m, Xtr, Ytr, Xva, Yva, job['seed'], device, cfg['epochs'], cfg['patience'],
                                  bs=cfg['bs'], log=log)
    torch.save(model.state_dict(), os.path.join(out_dir, job['tag'] + '.pt'))
    res = dict(job=job, history=hist, n_params=S.n_params(model), scaler_v=vs.state(), scaler_i=is_.state(), **info)
    res.update(S.evaluate(model, data, vs, is_, device, cfg))
    return res


gate, finetune, horizon = G.gate, F.finetune, F.horizon
