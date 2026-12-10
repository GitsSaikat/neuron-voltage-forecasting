"""Training and evaluation jobs for notebook 1 (run by background workers)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import spikelab as S
from spikelab import Persistence, ARX, evaluate, synth, baseline  # shared with notebook 2


def noisy(job, out_dir, device, log):
    """Original noise protocol: train on noisy traces (noisy input and noisy target), score against clean V."""
    cfg, sig, seed = job['cfg'], job['sigma'], job['seed']
    data = S.synthetic_dataset()
    vs, is_ = S.fit_scalers(data['train'])
    rng = np.random.default_rng(1000 * seed + int(10 * sig))
    for split in ('train', 'val'):
        for t in data[split]:
            t['Vn'] = t['V'] + rng.normal(0, sig, len(t['V']))
    Xtr, Ytr = S.windows(data['train'], vs, is_, cfg['stride'], key_in='Vn', key_out='Vn')
    Xva, Yva = S.windows(data['val'], vs, is_, cfg['stride_val'], key_in='Vn', key_out='Vn')
    model, hist, info = S.fit(job['model'], Xtr, Ytr, Xva, Yva, seed, device, cfg['epochs'], cfg['patience'], log=log)
    torch.save(model.state_dict(), os.path.join(out_dir, job['tag'] + '.pt'))
    rows = []
    rng = np.random.default_rng(777 + int(10 * sig))
    for split in ('test_interp', 'test_extrap'):
        for t in data[split]:
            Vn = t['V'] + rng.normal(0, sig, len(t['V']))
            pred = S.one_step(model, t, vs, is_, device, V_in=Vn)
            full = np.r_[t['V'][:S.L], pred]
            sc = S.spike_scores(t['V'], full)
            rows.append(dict(split=split, phenotype=t['phenotype'], amp=t['amp'],
                             rmse_clean=S.error_scores(pred, t['V'][S.L:])['rmse'],
                             rmse_input=float(np.sqrt(np.mean((Vn[S.L:] - t['V'][S.L:]) ** 2))),
                             gamma=sc['gamma'], jitter=sc['jitter'], count_err=sc['count_err']))
    return dict(job=job, history=hist, scaler_v=vs.state(), scaler_i=is_.state(), rows=rows, **info)
