"""Package mouse motor cortex patch-seq sweeps (Scala et al. 2021, DANDI 000008) for Kaggle.

Usage: python m1_prep.py NWB_DIR chosen.json OUT_DIR
Writes OUT_DIR/m1_sweeps.npz (V mV, I pA, 10 kHz, 100 ms before onset to 800 ms after) and m1_meta.json.
The files label V as volts and I as amperes, but the numbers are mV and pA; the ranges are checked.
"""
import sys, os, json, numpy as np, h5py

D, CH, OUT = sys.argv[1:4]
cells = json.load(open(CH))
N = 8000  # 800 ms at 10 kHz: 100 ms before onset, the 600 ms step, 100 ms after
Vs, Is, traces = [], [], []
for c in cells:
    f = h5py.File(os.path.join(D, c['file']), 'r')
    acq, stim = f['acquisition'], f['stimulus/presentation']
    by_amp = {}
    for k in acq:
        sk = 'CurrentClampStimulusSeries' + k[-3:]
        if sk in stim:
            I = stim[sk]['data'][()]
            nz = np.flatnonzero(np.abs(I) > 1e-9)
            if len(nz):
                by_amp[round(float(np.median(I[nz])), 1)] = k
    for split, amps in c['splits'].items():
        for amp in amps:
            k = by_amp[amp]
            a = acq[k]
            rate = float(a['starting_time'].attrs['rate'])
            assert rate == 25000.0
            V = a['data'][()].astype(np.float64)
            I = stim['CurrentClampStimulusSeries' + k[-3:]]['data'][()].astype(np.float64)
            assert -120 < V.min() and V.max() < 80, 'V is not in mV'
            assert abs(np.max(np.abs(I)) - abs(amp)) < 1e-6 and abs(amp) < 5000, 'I is not in pA'
            on = int(np.flatnonzero(np.abs(I) > 1e-9)[0])
            assert on == 2500, on
            # 25 kHz to 10 kHz by taking the latest raw sample at or before each 0.1 ms tick. No zero phase filter:
            # it would smear upcoming spikes into earlier samples and hand the predictors the future.
            k10 = np.floor(np.arange(int(min(len(V), len(I)) / 2.5)) * 2.5).astype(int)
            v, i = V[k10], I[k10]
            assert len(v) >= N, len(v)
            v, i = v[:N], i[:N]
            Vs.append(v.astype(np.float32)); Is.append(i.astype(np.float32))
            pk = np.sum((v[1:-1] > v[:-2]) & (v[1:-1] >= v[2:]) & (v[1:-1] > -10))
            traces.append(dict(specimen_id=c['cell'], line=c['family'], family=c['family'], rna_type=c['rtype'],
                               rna_conf=c['conf'], layer=c['layer'], cre=c['cre'], area='MOp' + c['layer'],
                               dendrite='spiny' if c['family'] in ('IT', 'PT', 'CT') else 'aspiny',
                               phenotype=c['family'], amp=amp, split=split, rate_in=rate, onset=1000,
                               n_spikes_10k=int(pk), sweep=k, file=c['file']))
    print(c['family'], c['cell'], {s: a for s, a in c['splits'].items()})
os.makedirs(OUT, exist_ok=True)
np.savez_compressed(os.path.join(OUT, 'm1_sweeps.npz'), V=np.stack(Vs), I=np.stack(Is))
meta = dict(fs_hz=10000, pre_ms=100, dur_ms=600, source='DANDI 000008 version 0.211014.0809 (Scala et al. 2021), CC BY 4.0',
            traces=traces, cells=[dict(specimen_id=c['cell'], line=c['family'], rna_type=c['rtype'], rna_conf=c['conf'],
                                       layer=c['layer'], cre=c['cre'], file=c['file'], splits=c['splits']) for c in cells])
json.dump(meta, open(os.path.join(OUT, 'm1_meta.json'), 'w'), indent=1)
print(len(traces), 'sweeps,', len(Vs[0]), 'samples each')
