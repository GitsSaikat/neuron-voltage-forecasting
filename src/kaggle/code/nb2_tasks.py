"""Jobs for notebook 2 (framing experiments), run by background workers."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.ensemble import IsolationForest
import spikelab as S
from spikelab import Persistence, ARX, evaluate, synth, baseline  # synth and baseline are shared with notebook 1

KINDS = list(S.ANOMALIES)
ALPHAS = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]
EVENT_ALPHAS = [0.01, 0.001]
CUR_SUBSETS = {2: [4, 14], 3: [4, 10, 14], 4: [4, 8, 12, 14], 6: [4, 6, 8, 10, 12, 14]}
FPR_GRID = np.r_[0.0, np.logspace(-4, 0, 61)]


def dataset(job):
    if job.get('data') == 'allen':
        return S.allen_dataset(job['allen_dir'], tuple(job['cfg']['crop']))
    return S.synthetic_dataset()


# ---------------------------------------------------------------- training jobs

def allen(job, out_dir, device, log):
    """Train one model on the Allen sweeps (all 16 cells pooled) and score it like the synthetic runs."""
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
    res.update(evaluate(model, data, vs, is_, device, cfg))
    return res


def ablate(job, out_dir, device, log):
    """The engine with one design choice changed: window length, width, depth or number of training currents."""
    cfg, Lw = job['cfg'], job['L']
    data = S.synthetic_dataset()
    train = [t for t in data['train'] if t['amp'] in CUR_SUBSETS[job['n_cur']]]
    vs, is_ = S.fit_scalers(train)
    Xtr, Ytr = S.windows(train, vs, is_, cfg['stride'], Lw)
    Xva, Yva = S.windows(data['val'], vs, is_, cfg['stride_val'], Lw)
    model, hist, info = S.fit(job['model'], Xtr, Ytr, Xva, Yva, job['seed'], device, cfg['epochs'], cfg['patience'],
                              bs=cfg.get('bs', 64), hidden=job['hidden'], layers=job['layers'], Lw=Lw, log=log)
    torch.save(model.state_dict(), os.path.join(out_dir, job['tag'] + '.pt'))
    rows = []
    for split in ('val', 'test_interp', 'test_extrap'):
        for t in data[split]:
            pred = S.one_step(model, t, vs, is_, device, Lw=Lw)
            sc = S.spike_scores(t['V'], np.r_[t['V'][:Lw], pred])
            rows.append(dict(split=split, phenotype=t['phenotype'], amp=t['amp'],
                             **S.error_scores(pred, t['V'][Lw:]), gamma=sc['gamma']))
    cl = S.closed_loop_rows(model, data['test_interp'], vs, is_, device, Lw=Lw)
    return dict(job=job, eval_version=S.EVAL_VERSION, history=hist, n_params=S.n_params(model), macs=S.macs(job['model'], job['hidden'], job['layers'], Lw),
                scaler_v=vs.state(), scaler_i=is_.state(), one_step=rows, closed_loop=cl, **info)


# ---------------------------------------------------------------- trust gate

def events(lab):
    cut = np.r_[0, np.flatnonzero(lab[1:] != lab[:-1]) + 1, len(lab)]
    return [(lab[a], a, b) for a, b in zip(cut[:-1], cut[1:]) if lab[a]]


def gate_sets(data, cfg, seed=7):
    """Anomaly sets built the same way for every detector (fixed seed)."""
    rng = np.random.default_rng(seed)
    tests = [t for s in ('test_interp', 'test_extrap') for t in data[s]][::cfg.get('every', 1)]
    n = len(tests[0]['V'])
    lo, hi = 2 * S.L, n - 60
    main = [S.inject(t['V'], KINDS, rng, lo, hi) for _ in range(cfg['repeats']) for t in tests]
    dose = {sc: [S.inject(t['V'], KINDS, rng, lo, hi, scale=sc) for _ in range(cfg['dose_repeats']) for t in tests]
            for sc in cfg['scales']}
    e2e = [S.inject(t['V'], [str(k) for k in rng.choice(KINDS, 2, replace=False)], rng, lo, hi) for t in tests]
    return dict(tests=tests, main=main, dose=dose, e2e=e2e)


def ignore_mask(lab, after):
    """Samples right after an anomaly still sit inside the input window, so they count as neither class."""
    m = np.zeros(len(lab), bool)
    m[:S.L] = True
    for _, a, b in events(lab):
        m[b:b + after] = True
    return m


def conformal(cal, alpha):
    n = len(cal)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float('inf') if k > n else float(np.partition(cal, k - 1)[k - 1])


def rolling_z(V, win=200, floor=0.5):
    pad = np.r_[np.full(win, V[0]), V]
    W = sliding_window_view(pad, win)[:-1]  # the 20 ms before each sample
    return np.abs(V - W.mean(1)) / (W.std(1) + floor)


def if_feats(V, I, vs, is_, k=20):
    z = vs.f(V)
    W = sliding_window_view(np.r_[np.full(k - 1, z[0]), z], k)
    return np.c_[W, np.diff(W, axis=1), is_.f(I)].astype(np.float32)


@torch.no_grad()
def predict_many(model, Vs, Is, vs, is_, device, chunk=200000):
    """One step predictions for many traces at once, batched across traces."""
    out, buf, lens = [], [], []
    def flush():
        X = torch.from_numpy(np.concatenate(buf))
        p = vs.inv(S.predict(model, X, device))
        out.extend(np.split(p, np.cumsum(lens)[:-1]))
        buf.clear(); lens.clear()
    for V, I in zip(Vs, Is):
        W = S.trace_windows(V, I, vs, is_)
        buf.append(W); lens.append(len(W))
        if sum(lens) >= chunk:
            flush()
    if buf:
        flush()
    return out


@torch.no_grad()
def predict_ahead(model, Vs, Is, vs, is_, device, H, chunk=100000):
    """H step ahead predictions: the model runs on its own output for H steps from each window (I stays known).
    Element j of the result predicts sample j + L + H - 1 from samples up to j + L - 1."""
    model.eval()
    out = []
    for V, I in zip(Vs, Is):
        W = S.trace_windows(V, I, vs, is_)
        N = len(W) - H + 1
        Iz = torch.from_numpy(is_.f(I).astype(np.float32)).to(device)
        res = []
        for a in range(0, N, chunk):
            b = min(N, a + chunk)
            x = torch.from_numpy(W[a:b]).to(device)
            for h in range(H):
                p = model(x)
                if h < H - 1:
                    nxt = torch.stack([p[:, 0], Iz[a + S.L + h:b + S.L + h]], 1)[:, None]
                    x = torch.cat([x[:, 1:], nxt], 1)
            res.append(p[:, 0].float().cpu().numpy())
        out.append(vs.inv(np.concatenate(res)))
    return out


def make_scorer(job, data, device, out_dir):
    """Returns f(Vs, Is) -> (scores, predictions or None). Scores pass through a 1 ms causal max."""
    det, cfg, w = job['detector'], job['cfg'], job['cfg']['w']
    if det == 'zscore':
        return lambda Vs, Is: ([S.causal_max(rolling_z(V), w) for V in Vs], None)
    vs, is_ = S.fit_scalers(data['train'])
    if det == 'iforest':
        F = np.concatenate([if_feats(t['V'], t['I'], vs, is_)[S.L:] for t in data['train']])
        F = F[np.random.default_rng(0).choice(len(F), min(len(F), cfg['if_fit']), replace=False)]
        forest = IsolationForest(n_estimators=100, random_state=0).fit(F)
        def f(Vs, Is):
            return [S.causal_max(-forest.score_samples(if_feats(V, I, vs, is_)), w) for V, I in zip(Vs, Is)], None
        return f
    if det in S.MODELS:
        run = json.load(open(os.path.join(out_dir, job['run'] + '.json')))
        vs, is_ = S.Scaler(**run['scaler_v']), S.Scaler(**run['scaler_i'])
        model = S.make_model(det)[0]
        model.load_state_dict(torch.load(os.path.join(out_dir, job['run'] + '.pt'), map_location=device))
    elif det == 'ARX':
        model = ARX(*S.windows(data['train'], vs, is_, cfg['stride']))
    else:
        model = Persistence()
    model.to(device).eval()
    H = job.get('horizon', 1)
    def f(Vs, Is):
        if H > 1:
            P = predict_ahead(model, Vs, Is, vs, is_, device, H)
            k = S.L + H - 1
            return [S.causal_max(np.r_[np.zeros(k), np.abs(V[k:] - p)], w) for V, p in zip(Vs, P)], None
        P = predict_many(model, Vs, Is, vs, is_, device)
        return [S.causal_max(np.r_[np.zeros(S.L), np.abs(V[S.L:] - p)], w) for V, p in zip(Vs, P)], P
    return f


def auc_rows(sc, labs, after):
    s = np.concatenate(sc)
    lab = np.concatenate(labs)
    ign = np.concatenate([ignore_mask(l, after) for l in labs])
    neg = (lab == '') & ~ign
    rows, roc = [], {}
    for kind in KINDS + ['any']:
        pos = (lab != '') if kind == 'any' else (lab == kind)
        if pos.sum() == 0:
            continue
        y = np.r_[np.ones(pos.sum()), np.zeros(neg.sum())]
        x = np.r_[s[pos], s[neg]]
        fpr, tpr, _ = roc_curve(y, x)
        roc[kind] = np.interp(FPR_GRID, fpr, tpr).round(4).tolist()
        rows.append(dict(kind=kind, auroc=float(roc_auc_score(y, x)), auprc=float(average_precision_score(y, x)),
                         prevalence=float(pos.sum() / (pos.sum() + neg.sum())), n_pos=int(pos.sum())))
    return rows, roc


def event_rows(sc, labs, thr, tail):
    rows, delays = [], {}
    for a in EVENT_ALPHAS:
        hits = {k: [] for k in KINDS}
        for s, lab in zip(sc, labs):
            for kind, i, j in events(lab):
                h = np.flatnonzero(s[i:j + tail] > thr[a])
                hits[kind].append(h[0] * S.DT if len(h) else np.nan)
        for kind, d in hits.items():
            d = np.asarray(d, float)
            if len(d):
                rows.append(dict(alpha=a, kind=kind, events=len(d), recall=float(np.mean(np.isfinite(d))),
                                 delay_median=float(np.nanmedian(d)) if np.isfinite(d).any() else np.nan,
                                 delay_p90=float(np.nanpercentile(d, 90)) if np.isfinite(d).any() else np.nan))
            delays[f'{a}_{kind}'] = d[np.isfinite(d)][:400].round(2).tolist()
    return rows, delays


def paired_event_auc(sc, labs, clean, tail, nT):
    """Each anomaly against the same stretch of the same trace without it: max score inside versus max score clean."""
    rows, pos, neg = [], {k: [] for k in KINDS}, {k: [] for k in KINDS}
    for i, (s, lab) in enumerate(zip(sc, labs)):
        c = clean[i % nT]
        for kind, a, b in events(lab):
            pos[kind].append(s[a:b + tail].max()); neg[kind].append(c[a:b + tail].max())
    allp, alln = [], []
    for kind in KINDS:
        if len(pos[kind]) < 2:
            continue
        p, n = np.asarray(pos[kind]), np.asarray(neg[kind])
        allp.append(p); alln.append(n)
        rows.append(dict(kind=kind, event_auroc=float(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n])),
                         events=len(p)))
    if allp:
        p, n = np.concatenate(allp), np.concatenate(alln)
        rows.append(dict(kind='any', event_auroc=float(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n])),
                         events=len(p)))
    return rows


def gate(job, out_dir, device, log):
    """Scores one detector on clean and corrupted held out traces; thresholds come from clean validation traces."""
    cfg = job['cfg']
    data = dataset(job)
    sets = gate_sets(data, cfg)
    score = make_scorer(job, data, device, out_dir)
    tests, nT = sets['tests'], len(sets['tests'])
    Is = lambda k: [tests[i % nT]['I'] for i in range(k)]
    after, tail = S.L + cfg['w'], cfg['w']

    cal, _ = score([t['V'] for t in data['val']], [t['I'] for t in data['val']])
    cal = np.concatenate([c[S.L:] for c in cal])
    thr = {a: conformal(cal, a) for a in ALPHAS}

    clean, clean_p = score([t['V'] for t in tests], Is(nT))
    T_s = sum(len(c) - S.L for c in clean) * S.DT / 1000
    validity = []
    for a in ALPHAS:
        over = [c[S.L:] > thr[a] for c in clean]
        edges = sum(int(o[0]) + int(np.sum(np.diff(o.astype(np.int8)) == 1)) for o in over)
        validity.append(dict(alpha=a, threshold=thr[a], exceed=float(np.mean(np.concatenate(over))), alarms_per_s=edges / T_s))
        for split in ('test_interp', 'test_extrap'):
            o = np.concatenate([c[S.L:] > thr[a] for c, t in zip(clean, tests) if t['split'] == split])
            validity[-1][f'exceed_{split}'] = float(o.mean())

    main, _ = score([v for v, _ in sets['main']], Is(len(sets['main'])))
    labs = [l for _, l in sets['main']]
    auc, roc = auc_rows(main, labs, after)
    ev_auc = paired_event_auc(main, labs, clean, tail, nT)
    ev, delays = event_rows(main, labs, thr, tail)
    log(f'{job["tag"]} event auroc {[(r["kind"], round(r["event_auroc"], 3)) for r in ev_auc]}')

    dose = []
    for sc, items in sets['dose'].items():
        ds, _ = score([v for v, _ in items], Is(len(items)))
        for r in paired_event_auc(ds, [l for _, l in items], clean, tail, nT):
            dose.append(dict(scale=sc, **r))

    if job.get('save'):
        e2e, e2e_p = score([v for v, _ in sets['e2e']], Is(len(sets['e2e'])))
        arr = dict(clean_s=np.stack(clean).astype(np.float32), e2e_s=np.stack(e2e).astype(np.float32))
        if clean_p is not None:
            arr.update(clean_p=np.stack(clean_p).astype(np.float32), e2e_p=np.stack(e2e_p).astype(np.float32))
        np.savez_compressed(os.path.join(out_dir, job['tag'] + '_scores.npz'), **arr)
    return dict(job=job, eval_version=S.EVAL_VERSION, thr=thr, validity=validity, auc=auc, event_auc=ev_auc, roc=roc, events=ev, delays=delays, dose=dose,
                cal_n=len(cal))
