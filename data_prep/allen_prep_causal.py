"""Rebuild the Allen Kaggle dataset without the zero phase filter.

Usage: python allen_prep_causal.py OLD_META NWB_DIR OUT_DIR
Same cells, sweeps, splits and window as the first Allen dataset (100 ms before onset to 1,150 ms after, 10 kHz), but each
0.1 ms tick takes the latest raw sample at or before it. allen_prep.py used scipy decimate with zero_phase=True,
whose FIR filter reaches about 1.2 ms into the future, so earlier samples carried part of the upcoming spike.
"""
import sys, os, json, numpy as np, h5py

OLD, D, OUT = sys.argv[1:4]
meta = json.load(open(OLD))
cells = {c['specimen_id']: c for c in meta['cells']}
PRE, N = 1000, 12500
Vs, Is = [], []
files = {}
for t in meta['traces']:
    sid = t['specimen_id']
    if sid not in files:
        files[sid] = h5py.File(os.path.join(D, f'{sid}.nwb'), 'r')
    f = files[sid]
    sw = cells[sid]['sweeps'][str(t['amp'])]['sweep']
    a, s = f[f'acquisition/timeseries/Sweep_{sw}'], f[f'stimulus/presentation/Sweep_{sw}']
    rate = float(a['starting_time'].attrs['rate'])
    V = a['data'][()].astype(np.float64) * 1e3  # stored in volts and amps; 'conversion' attrs are unreliable
    I = s['data'][()].astype(np.float64) * 1e12
    assert -150 < V.min() and V.max() < 100, 'unexpected voltage units'
    q = int(round(rate / 10000))
    on = np.abs(I - np.median(I)) > 0.5 * abs(t['amp'])
    d = np.diff(np.r_[0, on.astype(int), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    k0 = st[np.argmax(en - st)]
    idx = k0 - PRE * q + np.arange(N) * q
    assert idx[0] >= 0 and idx[-1] < min(len(V), len(I)), (sid, t['amp'])
    Vs.append(V[idx].astype(np.float32)); Is.append(I[idx].astype(np.float32))
os.makedirs(OUT, exist_ok=True)
np.savez_compressed(os.path.join(OUT, 'allen_sweeps.npz'), V=np.stack(Vs), I=np.stack(Is))
meta['source'] = meta['source'] + ' Resampled causally: each 0.1 ms tick takes the latest raw sample at or before it.'
meta['resample'] = 'causal'
json.dump(meta, open(os.path.join(OUT, 'allen_meta.json'), 'w'), indent=1)
print(len(Vs), 'sweeps rebuilt')
