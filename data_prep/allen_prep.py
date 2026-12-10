"""Extract long-square sweeps from Allen Cell Types NWB files, resample to 10 kHz, assign splits.

Usage: python allen_prep.py ALLEN_DIR   (expects chosen.json and nwb/<specimen_id>.nwb)
Writes ALLEN_DIR/allen_sweeps.npz-style pickle (allen_sweeps.pkl).
"""
import sys, os, json, pickle, numpy as np, h5py
from scipy.signal import decimate

FS_OUT = 10000.0
PRE_MS, DUR_MS = 50.0, 600.0


def load_sweep(f, sw):
    a = f[f'acquisition/timeseries/Sweep_{sw}']; s = f[f'stimulus/presentation/Sweep_{sw}']
    rate = float(a['starting_time'].attrs['rate'])
    # Data are stored in volts and amps; some files carry a wrong 'conversion' attribute, so it is ignored.
    V = a['data'][()].astype(np.float64) * 1e3     # mV
    I = s['data'][()].astype(np.float64) * 1e12    # pA
    assert -150 < V.min() and V.max() < 100, 'unexpected voltage units'
    return rate, V, I


def step_onset(I, amp, rate):
    on = np.abs(I - np.median(I)) > 0.5 * abs(amp)
    # longest contiguous run = the 1 s long square
    d = np.diff(np.r_[0, on.astype(int), 0]); st = np.where(d == 1)[0]; en = np.where(d == -1)[0]
    k = np.argmax(en - st)
    assert (en[k] - st[k]) / rate > 0.9, 'long square not found'
    return st[k]


def resample(x, rate, is_current=False):
    q = int(round(rate / FS_OUT))
    if is_current:
        return x[::q]
    out = x
    for f in ([4, 5] if q == 20 else [q]):
        out = decimate(out, f, ftype='fir', zero_phase=True)
    return out


def splits_for(amps):
    a = sorted(amps); ext = a[-1]; r = a[:-1]
    test = [r[i] for i in (1, 4, 7) if i < len(r)]; val = [r[2]]
    train = [x for x in r if x not in test + val]
    return dict(train=train, val=val, test_interp=test, test_extrap=[ext])


if __name__ == '__main__':
    D = sys.argv[1]
    cells = json.load(open(os.path.join(D, 'chosen.json')))
    traces = []
    for c in cells:
        f = h5py.File(os.path.join(D, 'nwb', f"{c['specimen_id']}.nwb"), 'r')
        sw = {int(k): v for k, v in c['sweeps'].items()}
        supra = sorted(a for a, v in sw.items() if v['n_spikes'] > 0)
        sub = sorted(a for a, v in sw.items() if v['n_spikes'] == 0 and 0 < a < supra[0])
        sp = splits_for(supra)
        if sub:
            sp['train'].append(sub[-1])     # one subthreshold step for the passive response
        for split, amps in sp.items():
            for amp in amps:
                rate, V, I = load_sweep(f, sw[amp]['sweep'])
                k0 = step_onset(I, amp, rate)
                a0 = k0 - int(PRE_MS / 1000 * rate); a1 = k0 + int(DUR_MS / 1000 * rate)
                v = resample(V[a0:a1], rate); i = resample(I[a0:a1], rate, True)
                n = min(len(v), len(i), int((PRE_MS + DUR_MS) / 1000 * FS_OUT))
                traces.append(dict(specimen_id=c['specimen_id'], line=c['line'], dendrite=c['dendrite'],
                                   phenotype=c['line'].split('-')[0], amp=amp, split=split, rate_in=rate,
                                   V=v[:n].astype(np.float64), I=i[:n].astype(np.float64)))
        print(c['line'], c['specimen_id'], {k: v for k, v in sp.items()}, 'rate', rate)
    pickle.dump(traces, open(os.path.join(D, 'allen_sweeps.pkl'), 'wb'))
    print(len(traces), 'traces;', 'length', len(traces[0]['V']))
