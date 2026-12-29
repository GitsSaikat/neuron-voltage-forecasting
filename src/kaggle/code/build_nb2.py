"""Builds notebook 2 (framing experiments) as an .ipynb file."""
import json, sys

cells = []
md = lambda s: cells.append(('markdown', s.strip('\n')))
code = lambda s: cells.append(('code', s.strip('\n')))

md('''
# Notebook 2: trust gate, pre-use checks and design guidelines

Experiments on using one step voltage forecasts to screen recordings: a recurrent engine, a trust gate that flags
samples the engine cannot vouch for, pass or fail checks before use, and design guidelines.

Covers the workflow and architecture diagrams, the trust gate on simulated data (six artifact types, four sizes,
four baseline detectors), an end to end system test, real recordings from the Allen Cell Types Database,
ablations behind the guidelines, measured deployment cost and the pass or fail protocol.

How to run on Kaggle: attach the Allen dataset (`allen_sweeps.npz` and `allen_meta.json`), GPU on (T4 x2 or P100). Internet is not needed.
Optional: attach the output of notebook 1 so its synthetic models are reused, or an earlier version of this notebook to resume.
Run once with `SMOKE = True`, then set `SMOKE = False` and use Save Version, Save & Run All.
Everything lands in `/kaggle/working/nb2`, and the last cell zips it.
''')

code(r'''
SMOKE = True  # False for the full run

import os, sys, glob, json, time, shutil, platform, warnings, copy
from collections import Counter
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from IPython.display import display, FileLink
warnings.filterwarnings('ignore')
T_START = time.time()

KAGGLE = os.path.exists('/kaggle/working')
WORK = '/kaggle/working' if KAGGLE else os.path.abspath('work')
INPUT = '/kaggle/input' if KAGGLE else os.path.abspath('input')
OUT = os.path.join(WORK, 'nb2_smoke' if SMOKE else 'nb2')
RUNS, FIGS, TABS = (os.path.join(OUT, d) for d in ('runs', 'figures', 'tables'))
for d in (RUNS, FIGS, TABS):
    os.makedirs(d, exist_ok=True)
os.chdir(WORK)

n_gpus = torch.cuda.device_count()
device = 'cuda' if n_gpus else 'cpu'
print('python', platform.python_version(), '| torch', torch.__version__, '| numpy', np.__version__, '| pandas', pd.__version__)
print('gpus:', [torch.cuda.get_device_name(i) for i in range(n_gpus)] or 'none, using cpu')
print('mode:', 'smoke' if SMOKE else 'full', '| output:', OUT)

# required input: the Allen sweeps (allen_sweeps.npz and allen_meta.json)
hits = sorted(glob.glob(f'{INPUT}/**/allen_sweeps.npz', recursive=True))
assert hits, 'attach the Allen dataset (allen_sweeps.npz and allen_meta.json)'
ALLEN = os.path.dirname(hits[0])
assert os.path.exists(f'{ALLEN}/allen_meta.json'), 'allen_meta.json must sit next to allen_sweeps.npz'
npz, META = np.load(f'{ALLEN}/allen_sweeps.npz'), json.load(open(f'{ALLEN}/allen_meta.json'))
assert npz['V'].shape == npz['I'].shape and npz['V'].shape[0] == len(META['traces'])
print('allen folder:', ALLEN)
print('sweeps', npz['V'].shape, '| cells', len(META['cells']), '| sampling', META['fs_hz'], 'Hz')
print('V', round(float(npz['V'].min()), 1), 'to', round(float(npz['V'].max()), 1), 'mV | I', npz['I'].min(), 'to', npz['I'].max(), 'pA')
print('sweeps per split', dict(Counter(t['split'] for t in META['traces'])))

# optional inputs: notebook 1 output (synthetic models are reused) and an earlier version of this notebook (resume)
def bring(pattern):
    n = 0
    for f in sorted(glob.glob(pattern, recursive=True)):
        if os.path.basename(f).startswith('jobs_'):
            continue
        stem = f[:-5]
        for ext in ('.json', '.pt', '_scores.npz'):
            dst = os.path.join(RUNS, os.path.basename(stem) + ext)
            if os.path.exists(stem + ext) and not os.path.exists(dst):
                shutil.copy(stem + ext, dst)
        n += 1
    return n

if SMOKE:
    print('smoke mode: attached runs are ignored so every step runs')
else:
    print('synthetic runs from notebook 1:', bring(f'{INPUT}/**/nb1/runs/synth_*.json') + bring(f'{INPUT}/**/nb1/runs/base_*.json'))
    print('finished runs from an earlier version:', bring(f'{INPUT}/**/nb2/runs/*.json'))
''')

md('Shared code, written to files so background workers can import it.')
code('%%writefile spikelab.py\n' + open('spikelab.py').read())
code('%%writefile nb2_tasks.py\n' + open('nb2_tasks.py').read())

code(r'''
import importlib
sys.path.insert(0, WORK)
import spikelab as S, nb2_tasks as T
importlib.reload(S); importlib.reload(T)
from scipy.stats import wilcoxon, friedmanchisquare, rankdata
from matplotlib.patches import Polygon, Rectangle, Circle, FancyArrowPatch, FancyBboxPatch, Patch
SCRIPT, TASKS = os.path.abspath('spikelab.py'), os.path.abspath('nb2_tasks.py')

ENGINE = 'GRU'  # engine of the proposed system; switch to the winner of notebook 1 if it differs
SEEDS, GATE_SEEDS, ABL_SEEDS = [0, 1, 2, 3, 4], [0, 1, 2], [0, 1, 2]
CFG_SYN = dict(epochs=80, patience=15, stride=2, stride_val=4, sigmas=[])
CFG_ALLEN = dict(epochs=60, patience=10, stride=4, stride_val=8, bs=128, crop=[500, 7000], sigmas=[])
CFG_ABL = dict(epochs=80, patience=15, stride=2, stride_val=4)
ABL = dict(L=[10, 25, 100], hidden=[32, 64, 128], layers=[1, 3], n_cur=[2, 3, 4])
CFG_GATE = dict(repeats=4, dose_repeats=2, scales=[0.25, 0.5, 1.0, 1.5], w=10, stride=2, if_fit=50000)
HORIZON = 10  # samples ahead for the second gate score (1 ms)
# pass marks of the protocol, for the intended use: one step forecasting plus a gate (closed loop is reported, not required)
VERIFY = dict(arx_ratio=0.5, out_in_ratio=2.0, gate_margin=0.1, alarm_ratio=2.0, channels=1.0)
PER_GPU = 2  # worker processes per GPU
if SMOKE:
    SEEDS, GATE_SEEDS, ABL_SEEDS = [0], [0], [0]
    CFG_SYN.update(epochs=2, patience=2, stride=25, stride_val=50)
    CFG_ALLEN.update(epochs=2, patience=2, stride=40, stride_val=80, crop=[500, 2500])
    CFG_ABL.update(epochs=2, patience=2, stride=25, stride_val=50)
    ABL = dict(L=[25], hidden=[64], layers=[1], n_cur=[3])
    CFG_GATE.update(repeats=1, dose_repeats=1, scales=[0.5, 1.0], if_fit=10000, every=4)
    HORIZON = 2
CFG_GATE_A = dict(CFG_GATE, crop=CFG_ALLEN['crop'], stride=CFG_ALLEN['stride'])
BASE = dict(L=S.L, hidden=256, layers=2, n_cur=6)
print('engine', ENGINE, '| seeds', SEEDS, '| gate seeds', GATE_SEEDS, '| ablation seeds', ABL_SEEDS)
print('synthetic', CFG_SYN); print('allen', CFG_ALLEN); print('gate', CFG_GATE, '| horizon', HORIZON)
''')

code(r'''
NAVY, BLUE, ORANGE, RUST, GREY, LIGHT, SKY, PURPLE, GREEN = '#2C3E50', '#2E86C1', '#E67E22', '#A04000', '#95A5A6', '#F4F6F7', '#5DADE2', '#7D3C98', '#1E8449'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7,
                     'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.3, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left', 'axes.edgecolor': NAVY, 'axes.labelcolor': NAVY,
                     'xtick.color': NAVY, 'ytick.color': NAVY, 'text.color': NAVY, 'legend.frameon': False})
COL = {'LSTM': BLUE, 'GRU': ORANGE, 'RNN': GREEN, 'StabRNN': PURPLE, 'TCN': RUST, 'MLP': SKY, 'ARX': GREY, 'Persistence': '#BFC9CA'}
MARK = {'LSTM': 'o', 'GRU': 's', 'RNN': '^', 'StabRNN': 'v', 'TCN': 'D', 'MLP': 'P', 'ARX': 'x', 'Persistence': '+'}
ALL = S.MODELS + ['ARX', 'Persistence']
name = lambda m: S.NAMES.get(m, m)
KIND_NAME = {'spike_drop': 'Dropped spike', 'spike_insert': 'Inserted spike', 'amp_scale': 'Shrunk spike',
             'flatline': 'Flat line', 'drift': 'Baseline drift', 'noise_burst': 'Noise burst', 'any': 'Any'}
DNAME = {'ARX': 'ARX residual', 'Persistence': 'Persistence residual', 'zscore': 'Rolling z score', 'iforest': 'Isolation forest'}
ENG, ENG_AHEAD = name(ENGINE), f'{name(ENGINE)}, {HORIZON * S.DT:g} ms ahead'
DET_ORDER = [name(m) for m in S.MODELS] + [ENG_AHEAD] + list(DNAME.values())
DCOL = {**{name(m): COL[m] for m in S.MODELS}, ENG_AHEAD: NAVY, 'ARX residual': GREY, 'Persistence residual': '#BFC9CA',
        'Rolling z score': '#7F8C8D', 'Isolation forest': '#B9770E'}
DLS = {ENG_AHEAD: '--', 'ARX residual': '--', 'Persistence residual': ':', 'Rolling z score': '-.',
       'Isolation forest': (0, (3, 1, 1, 1, 1, 1))}
KEY_DETS = [ENG, ENG_AHEAD, 'ARX residual', 'Rolling z score', 'Isolation forest']
TESTSETS = ('test_interp', 'test_extrap')


def shade(c, f):
    c = np.array(plt.matplotlib.colors.to_rgb(c))
    return tuple(c + (1 - c) * f) if f > 0 else tuple(c * (1 + f))


def save_fig(fig, slug):
    fig.savefig(f'{FIGS}/{slug}.pdf', bbox_inches='tight', pad_inches=0.02)
    fig.savefig(f'{FIGS}/{slug}.png', dpi=600, bbox_inches='tight', pad_inches=0.02)
    plt.show()
    plt.close(fig)


def save_table(df, slug, caption):
    df.to_csv(f'{TABS}/{slug}.csv', index=False)
    with open(f'{TABS}/{slug}.tex', 'w') as fh:
        fh.write(df.to_latex(index=False, escape=True, caption=caption, label=f'tab:{slug}'))
    print(caption)
    display(df)


def pm(m, s, d=2):
    if not np.isfinite(m):
        return ''
    return f'{m:.{d}f} ± {s:.{d}f}' if np.isfinite(s) else f'{m:.{d}f}'


def mean_sd(x, d=2):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return pm(x.mean(), x.std(ddof=1) if len(x) > 1 else np.nan, d) if len(x) else ''


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e)))) if np.size(e) else np.nan


def load_runs(prefix):
    out = {}
    for f in sorted(glob.glob(f'{RUNS}/{prefix}*.json')):
        r = json.load(open(f))
        out.setdefault(r['job']['model'], []).append(r)
    return out


def frame(R, key):
    return pd.DataFrame([dict(model=m, seed=r['job'].get('seed'), **x) for m, runs in R.items() for r in runs for x in r[key]])


def per_seed(df, col, by=('model',)):
    """Mean over traces within each seed, then mean ± SD over seeds."""
    s = df.groupby(list(by) + ['seed'], dropna=False)[col].mean().reset_index()
    return s.groupby(list(by))[col].agg(['mean', 'std'])


def load_model(tag, m, hidden=256, layers=2, Lw=S.L):
    if m == 'Persistence':
        net = S.Persistence()
    elif m == 'ARX':
        net = S.ARX(Lw=Lw)
    else:
        net = S.make_model(m, hidden, layers, Lw)[0]
    if m != 'Persistence':
        net.load_state_dict(torch.load(f'{RUNS}/{tag}.pt', map_location=device))
    return net.to(device).eval()


def scalers(run):
    return S.Scaler(**run['scaler_v']), S.Scaler(**run['scaler_i'])


def holm(p):
    p = np.asarray(p, float)
    order, out, run = np.argsort(p), np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i])
        out[i] = min(1.0, run)
    return out


def compare(df, col, ref, others, unit=('phenotype', 'amp')):
    """Wilcoxon signed rank on per trace values averaged over seeds, Holm corrected, matched pairs rank biserial r."""
    piv = df.groupby(['model', *unit])[col].mean().unstack(0)
    rows = []
    for o in others:
        if o not in piv or ref not in piv:
            continue
        d = (piv[ref] - piv[o]).dropna()
        if len(d) < 6 or np.allclose(d, 0):
            rows.append(dict(comparison=f'{name(ref)} vs {name(o)}', n=len(d), median_diff=np.nan, p=np.nan, r_rb=np.nan))
            continue
        nz = d[d != 0].to_numpy()
        rk = rankdata(np.abs(nz))
        rows.append(dict(comparison=f'{name(ref)} vs {name(o)}', n=len(d), median_diff=float(np.median(d)),
                         p=float(wilcoxon(d).pvalue), r_rb=float((rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum())))
    t = pd.DataFrame(rows)
    if len(t):
        t['p_holm'] = holm(t['p'].fillna(1.0))
    return t


def friedman(df, col, models, unit=('phenotype', 'amp')):
    piv = df[df.model.isin(models)].groupby(['model', *unit])[col].mean().unstack(0)
    piv = piv[[m for m in models if m in piv]].dropna()
    if piv.shape[1] < 3 or len(piv) < 3:
        return np.nan, np.nan, {}
    st = friedmanchisquare(*[piv[m] for m in piv])
    return float(st.statistic), float(st.pvalue), piv.rank(axis=1).mean().to_dict()


def dname(job):
    d = job['detector']
    if d in S.MODELS:
        return name(d) + (f', {job["horizon"] * S.DT:g} ms ahead' if job.get('horizon', 1) > 1 else '')
    return DNAME[d]


def load_gate(dset):
    G = {}
    for f in sorted(glob.glob(f'{RUNS}/gate_{dset}_*.json')):
        r = json.load(open(f))
        G.setdefault(dname(r['job']), []).append(r)
    return {d: G[d] for d in DET_ORDER if d in G}


def gframe(G, key):
    return pd.DataFrame([dict(detector=d, seed=r['job'].get('seed', 0), **x) for d, runs in G.items() for r in runs
                         for x in r[key]])


def det_table(df, col, d=3, kinds=None):
    kinds = kinds or [k for k in T.KINDS + ['any'] if k in set(df.kind)]
    g = df.groupby(['detector', 'kind', 'seed'])[col].mean().groupby(['detector', 'kind']).agg(['mean', 'std'])
    t = g.apply(lambda r: pm(r['mean'], r['std'], d), axis=1).unstack('kind')
    t = t.reindex([x for x in DET_ORDER if x in t.index])[[k for k in kinds if k in t.columns]]
    t.columns = [KIND_NAME[k] for k in t.columns]
    return t.reset_index()

print('helpers ready')
''')

md('## 1. The system: workflow and architecture')
code(open('nb2_diagrams.py').read() + r'''


allen_full = S.allen_dataset(ALLEN)
demo_v = S.make_traces('demo', [10])[0]['V'][150:1400]
rich = max((t for t in allen_full['test_interp'] if t['cls'] == 'excitatory'), key=lambda t: len(t['spikes']))
draw_workflow(demo_v, rich['V'][600:2600], save_fig)
ARCH = draw_architecture(ENGINE, save_fig)

rows = [
    dict(component='Signals', choice='7 Izhikevich phenotypes; 16 Allen mouse visual cortex cells (8 spiny, 8 aspiny)',
         setting='dt 0.1 ms; step currents; Allen sweeps cropped to step onset minus 50 ms to plus 600 ms'),
    dict(component='Split', choice='by step current, never by time',
         setting='train 4 to 14 (even), validate 7 and 13, test 5, 9, 11 inside, 17 and 20 outside, 25 far; Allen: same idea per cell'),
    dict(component='Input', choice=f'window of {S.L} samples of (V, I)', setting='5 ms; min max scaled to [-1, 1] on training traces only'),
    dict(component='Engine', choice=f'{name(ENGINE)}, 2 layers of 256, head 128 and 64',
         setting=f"{ARCH['total']:,} parameters, {ARCH['macs'] / 1e6:.1f} M MACs per sample"),
    dict(component='Training', choice='AdamW, MSE on the next sample, early stopping on validation MSE',
         setting=f"lr 1e-3, batch 64 (Allen {CFG_ALLEN['bs']}), up to {CFG_SYN['epochs']} epochs (Allen {CFG_ALLEN['epochs']})"),
    dict(component='Trust gate score', choice=f'one step residual; second score {HORIZON * S.DT:g} ms ahead',
         setting=f"max over the last {CFG_GATE['w'] * S.DT:g} ms (causal)"),
    dict(component='Threshold', choice='split conformal quantile of clean validation scores', setting='alpha 0.01 and 0.001'),
    dict(component='Verification', choice='pass or fail checks before deployment',
         setting=f"one step RMSE <= {VERIFY['arx_ratio']:g} x ARX, outside RMSE <= {VERIFY['out_in_ratio']:g} x inside, "
                 f"gate AUROC >= best classic detector + {VERIFY['gate_margin']:g}, false alarms inside the range <= {VERIFY['alarm_ratio']:g} alpha, "
                 f"at least {VERIFY['channels']:g} channel at 10 kHz; closed loop reported only"),
]
save_table(pd.DataFrame(rows), 'table01_system', 'Components of the forecasting and screening workflow and their settings')
''')

md('## 2. Training: Allen models, synthetic models for the gate, ablations')
code(r'''
def job(task, tag, **kw):
    return dict(task=task, tag=tag, tasks=TASKS, **kw)

def abl_tag(c, s):
    return f'abl_L{c["L"]}_h{c["hidden"]}_n{c["layers"]}_c{c["n_cur"]}_s{s}'

AL = dict(data='allen', allen_dir=ALLEN, cfg=CFG_ALLEN)
jobs = [job('allen', f'allen_{m}_s{s}', model=m, seed=s, **AL) for s in SEEDS for m in S.MODELS]
jobs += [job('allen', f'allen_{m}', model=m, seed=0, **AL) for m in ('ARX', 'Persistence')]
jobs += [job('synth', f'synth_{m}_s{s}', model=m, seed=s, cfg=CFG_SYN) for s in GATE_SEEDS for m in S.MODELS]
jobs += [job('baseline', f'base_{m}', model=m, seed=0, cfg=CFG_SYN) for m in ('ARX', 'Persistence')]
ABL_CFGS = [dict(BASE, **{k: v}) for k, vals in ABL.items() for v in vals]
jobs += [job('ablate', abl_tag(c, s), model=ENGINE, seed=s, cfg=CFG_ABL, **c) for c in ABL_CFGS for s in ABL_SEEDS]
jobs.sort(key=lambda j: (j['task'] != 'allen', j.get('L', S.L) < 100))  # longest first
print(len(jobs), 'training jobs on', max(1, n_gpus * PER_GPU) if n_gpus else 2, 'workers')
if not SMOKE:  # runs copied from earlier versions: closed loop rescored from saved weights, ARX and persistence refitted
    S.refresh_runs(RUNS, device, ALLEN, tuple(CFG_ALLEN['crop']))
S.launch(jobs, RUNS, SCRIPT, n_gpus, PER_GPU)
''')

code(r'''
# smoke only: a rough upper bound for the full run, scaled from the smoke timings on this machine
if SMOKE:
    def stats(prefix):
        rs = [json.load(open(f)) for f in glob.glob(f'{RUNS}/{prefix}*.json')]
        rs = [r for r in rs if r.get('history')]
        if not rs:
            return np.nan, np.nan
        ep = np.median([r['train_seconds'] / max(1, r['epochs_run']) for r in rs])
        ev = np.median([r.get('job_seconds', r['train_seconds']) - r['train_seconds'] for r in rs])
        return ep, ev
    n_slots = max(1, n_gpus * PER_GPU) if n_gpus else 2
    syn_ratio = 25 / 2  # windows per epoch, full over smoke
    allen_ratio = (6450 / 4) / (1950 / 40)
    ep_s, ev_s = stats('synth_'); ep_a, ev_a = stats('allen_'); ep_b, ev_b = stats('abl_')
    full = (30 * (ep_a * allen_ratio * 60 + ev_a * 3.3) + 18 * (ep_s * syn_ratio * 80 + ev_s) +
            39 * (ep_b * syn_ratio * 80 * 1.2 + ev_b))
    g = [json.load(open(f)).get('job_seconds', 0) for f in glob.glob(f'{RUNS}/gate_*.json')]
    gate_full = np.sum(g) * (14 / 5) * 2.5 if g else 0
    est_h = (full + gate_full) / n_slots / 3600
    print(f'rough full run estimate on this hardware: {est_h:.1f} h (all epochs used, so an upper bound)')
    if est_h > 11:
        print('over budget: lower SEEDS or ABL_SEEDS, or raise the strides, before the full run')
''')

code(r'''
GA_CFG = dict(data='allen', allen_dir=ALLEN, cfg=CFG_GATE_A)
GS_CFG = dict(data='synth', cfg=CFG_GATE)
gjobs = []
for dset, kw in (('synth', GS_CFG), ('allen', GA_CFG)):
    for s in GATE_SEEDS:
        first = s == GATE_SEEDS[0]
        gjobs += [job('gate', f'gate_{dset}_{m}_s{s}', detector=m, run=f'{dset}_{m}_s{s}', seed=s, save=first, **kw)
                  for m in S.MODELS]
        gjobs.append(job('gate', f'gate_{dset}_{ENGINE}ahead_s{s}', detector=ENGINE, horizon=HORIZON,
                         run=f'{dset}_{ENGINE}_s{s}', seed=s, save=first, **kw))
    gjobs += [job('gate', f'gate_{dset}_{d}', detector=d, seed=0, save=True, **kw) for d in DNAME]
gjobs.sort(key=lambda j: -j.get('horizon', 1))
print(len(gjobs), 'gate jobs')
S.launch(gjobs, RUNS, SCRIPT, n_gpus, PER_GPU)
GS, GA = load_gate('synth'), load_gate('allen')
print('synthetic detectors', {d: len(v) for d, v in GS.items()})
print('allen detectors', {d: len(v) for d, v in GA.items()})
''')

md('## 3. Trust gate on simulated data')
code(r'''
data_s = S.synthetic_dataset()
ex = [t for t in data_s['test_interp'] if t['phenotype'] == 'RS' and t['amp'] == 11][0]
fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.6), sharey=True)
for ax, kind in zip(axes.flat, T.KINDS):
    V, lab = S.inject(ex['V'], [kind], np.random.default_rng(3), 2 * S.L, len(ex['V']) - 60)
    ev = T.events(lab)
    ax.set_title(KIND_NAME[kind])
    if not ev:
        continue
    _, a, b = ev[0]
    lo, hi = max(0, a - 120), min(len(V), b + 120)
    tt = np.arange(lo, hi) * S.DT
    ax.axvspan(a * S.DT, b * S.DT, color=shade(ORANGE, 0.75), lw=0)
    ax.plot(tt, ex['V'][lo:hi], color=NAVY, lw=0.8, label='clean')
    ax.plot(tt, V[lo:hi], color=ORANGE, lw=0.8, ls='--', label='observed')
for ax in axes[-1]:
    ax.set_xlabel('Time (ms)')
for ax in axes[:, 0]:
    ax.set_ylabel('V (mV)')
axes[0, 0].legend(loc='lower left', fontsize=5.5)
fig.tight_layout()
save_fig(fig, 'fig03_artifact_catalogue')

dur = {'spike_drop': 4.0, 'spike_insert': 4.0, 'amp_scale': 4.0, 'flatline': 5.0, 'drift': 20.0, 'noise_burst': 5.0}
size = {'spike_drop': 'not scaled', 'spike_insert': 'spike height', 'amp_scale': 'share of height removed (60% at 1)',
        'flatline': 'not scaled', 'drift': 'bump height (15 mV at 1)', 'noise_burst': 'noise SD (8 mV at 1)'}
rows = [dict(artifact=KIND_NAME[k], what_happens=S.ANOMALIES[k], labelled_ms=dur[k], size_knob=size[k]) for k in T.KINDS]
save_table(pd.DataFrame(rows), 'table02_artifacts', 'Artifacts injected into held out traces; each trace carries all six at random places')
''')

code(r'''
EA, SA = gframe(GS, 'event_auc'), gframe(GS, 'auc')
if len(EA):
    save_table(det_table(EA, 'event_auroc'), 'table03_gate_event_auroc',
               'Event AUROC on simulated held out traces: each artifact against the same stretch without it (mean ± SD over seeds)')
    save_table(det_table(SA, 'auroc'), 'table04_gate_sample_auroc',
               'Sample AUROC: artifact samples against clean samples (samples just after an artifact excluded)')
    save_table(det_table(SA, 'auprc'), 'table05_gate_auprc', 'Sample average precision (prevalence is the share of artifact samples)')

    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.7), sharex=True, sharey=True)
    for ax, kind in zip(axes.flat, T.KINDS + ['any']):
        for d in KEY_DETS:
            curves = [r['roc'][kind] for r in GS.get(d, []) if kind in r['roc']]
            if curves:
                ax.plot(T.FPR_GRID, np.mean(curves, 0), color=DCOL[d], ls=DLS.get(d, '-'), lw=0.9, label=d)
        ax.plot([1e-4, 1], [1e-4, 1], color=GREY, lw=0.4, ls=':')
        ax.set_xscale('log'); ax.set_xlim(1e-4, 1); ax.set_ylim(0, 1.02); ax.set_title(KIND_NAME[kind])
    axes[-1, -1].axis('off')
    h, l = axes[0, 0].get_legend_handles_labels()
    axes[-1, -1].legend(h, l, loc='center', fontsize=5.8)
    axes[1, 3].set_visible(True)
    for ax in axes[-1]:
        ax.set_xlabel('False positive rate')
    for ax in axes[:, 0]:
        ax.set_ylabel('True positive rate')
    fig.tight_layout()
    save_fig(fig, 'fig04_gate_roc')
''')

code(r'''
def heat(ax, df, title):
    g = df.groupby(['detector', 'kind'])['event_auroc'].mean().unstack('kind')
    g = g.reindex([d for d in DET_ORDER if d in g.index])[[k for k in T.KINDS + ['any'] if k in g.columns]]
    im = ax.imshow(g.values, cmap='Blues', vmin=0.4, vmax=1.0, aspect='auto')
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            v = g.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=5.4, color='white' if v > 0.8 else NAVY)
    ax.set_xticks(range(g.shape[1])); ax.set_xticklabels([KIND_NAME[k] for k in g.columns], rotation=35, ha='right')
    ax.set_yticks(range(g.shape[0])); ax.set_yticklabels(g.index)
    ax.set_title(title)
    for s in ax.spines.values():
        s.set_visible(False)
    return im

if len(EA):
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    im = heat(ax, EA, 'Event AUROC, simulated data')
    fig.colorbar(im, ax=ax, shrink=0.7, label='AUROC')
    save_fig(fig, 'fig05_gate_auroc_heatmap')

    DO = gframe(GS, 'dose')
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.6), sharex=True, sharey=True)
    for ax, kind in zip(axes.flat, T.KINDS):
        for d in KEY_DETS:
            x = DO[(DO.detector == d) & (DO.kind == kind)].groupby('scale')['event_auroc'].mean()
            if len(x):
                ax.plot(x.index, x.values, color=DCOL[d], ls=DLS.get(d, '-'), marker='o', ms=2.5, lw=0.9, label=d)
        ax.axhline(0.5, color=GREY, lw=0.4, ls=':')
        ax.set_title(KIND_NAME[kind]); ax.set_ylim(0, 1.02)
    for ax in axes[-1]:
        ax.set_xlabel('Artifact size (1 = default)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Event AUROC')
    axes[0, -1].legend(fontsize=5.3, loc='lower right')
    fig.tight_layout()
    save_fig(fig, 'fig06_gate_dose_response')
''')

code(r'''
def events_table(G):
    E, Vd = gframe(G, 'events'), gframe(G, 'validity')
    rows = []
    for d in [x for x in DET_ORDER if x in G]:
        for a in T.EVENT_ALPHAS:
            e = E[(E.detector == d) & (E.alpha == a)]
            if not len(e):
                continue
            row = dict(detector=d, alpha=a)
            for k in T.KINDS:
                row[f'recall {KIND_NAME[k].lower()}'] = mean_sd(e[e.kind == k].groupby('seed').recall.mean(), 2)
            row['median delay ms'] = mean_sd(e.groupby('seed').delay_median.mean(), 2)
            row['false alarms per s'] = mean_sd(Vd[(Vd.detector == d) & (Vd.alpha == a)].alarms_per_s, 2)
            rows.append(row)
    return pd.DataFrame(rows)

def validity_table(G):
    Vd = gframe(G, 'validity')
    rows = []
    for d in [x for x in DET_ORDER if x in G]:
        v = Vd[Vd.detector == d]
        row = dict(detector=d)
        for a in T.ALPHAS:
            row[f'alpha {a:g}'] = f"{v[v.alpha == a].exceed.mean():.4f}"
        x = v[v.alpha == 0.01]
        row['inside currents at 0.01'] = f'{x.exceed_test_interp.mean():.4f}'
        row['outside currents at 0.01'] = f'{x.exceed_test_extrap.mean():.4f}'
        rows.append(row)
    return pd.DataFrame(rows)

if GS:
    save_table(events_table(GS), 'table06_gate_events', 'Detection of whole artifacts at two alpha levels (simulated), with false alarms on clean traces')
    save_table(validity_table(GS), 'table07_gate_validity', 'Share of clean held out samples above the threshold; a valid gate stays near alpha')

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, G, title in ((axes[0], GS, 'Simulated'), (axes[1], GA, 'Allen recordings')):
        Vd = gframe(G, 'validity') if G else pd.DataFrame()
        for d in KEY_DETS:
            if not len(Vd) or d not in set(Vd.detector):
                continue
            x = Vd[Vd.detector == d].groupby('alpha').exceed.mean()
            ax.plot(x.index, x.values, color=DCOL[d], ls=DLS.get(d, '-'), marker='o', ms=2.5, lw=0.9, label=d)
        a = np.array(T.ALPHAS)
        ax.plot(a, a, color=GREY, lw=0.6, ls=':'); ax.fill_between(a, a, 2 * a, color=LIGHT, lw=0)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Target alpha'); ax.set_title(title)
    axes[0].set_ylabel('Share of clean samples flagged')
    axes[1].legend(fontsize=5.5, loc='upper left')
    save_fig(fig, 'fig07_gate_validity')

    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    pos = 0
    for k, kind in enumerate(T.KINDS):
        for j, d in enumerate((ENG, ENG_AHEAD)):
            vals = [v for r in GS.get(d, []) for v in r['delays'].get(f'0.01_{kind}', [])]
            if vals:
                b = ax.boxplot(vals, positions=[k * 3 + j], widths=0.75, patch_artist=True, showfliers=False)
                for p in b['boxes']:
                    p.set(facecolor=shade(DCOL[d], 0.4), edgecolor=NAVY, lw=0.5)
                for p in b['medians']:
                    p.set(color=NAVY)
    ax.set_xticks([k * 3 + 0.5 for k in range(len(T.KINDS))]); ax.set_xticklabels([KIND_NAME[k] for k in T.KINDS], rotation=25, ha='right')
    ax.set_ylabel('Delay to first flag (ms)'); ax.set_title('Detection delay at alpha 0.01')
    ax.legend([Patch(fc=shade(DCOL[d], 0.4), ec=NAVY) for d in (ENG, ENG_AHEAD)], [ENG, ENG_AHEAD], fontsize=5.5)
    save_fig(fig, 'fig08_gate_delay')
''')

md('## 4. End to end system test: forecast, then accept or flag')
code(r'''
def e2e(G, data, cfg, label):
    eng = [r for r in G.get(ENG, []) if r['job'].get('save')]
    if not eng:
        return pd.DataFrame(), None
    sets = T.gate_sets(data, cfg)
    Z = np.load(f"{RUNS}/{eng[0]['job']['tag']}_scores.npz")
    clean = np.stack([t['V'] for t in sets['tests']])[:, S.L:]
    labs = np.stack([l for _, l in sets['e2e']])
    err, an = np.abs(Z['e2e_p'] - clean), labs[:, S.L:] != ''
    ign = np.stack([T.ignore_mask(l, S.L + cfg['w']) for l in labs])[:, S.L:]
    rows = [dict(data=label, detector='no gate, clean input', alpha=np.nan, rmse_accepted=rmse(Z['clean_p'] - clean), accepted=1.0),
            dict(data=label, detector='no gate, corrupted input', alpha=np.nan, rmse_accepted=rmse(err), accepted=1.0)]
    for d, runs in G.items():
        r = [x for x in runs if x['job'].get('save')]
        if not r or not os.path.exists(f"{RUNS}/{r[0]['job']['tag']}_scores.npz"):
            continue
        sc = np.load(f"{RUNS}/{r[0]['job']['tag']}_scores.npz")['e2e_s'][:, S.L:]
        for a in T.EVENT_ALPHAS:
            flag = sc > r[0]['thr'][str(a)]
            hit = [flag[k, max(0, i - S.L):j - S.L + cfg['w']].any() for k, l in enumerate(labs) for _, i, j in T.events(l)]
            rows.append(dict(data=label, detector=d, alpha=a, accepted=float(1 - flag.mean()), event_recall=float(np.mean(hit)),
                             flagged_artifact=float(flag[an].mean()), flagged_clean=float(flag[~an & ~ign].mean()),
                             rmse_accepted=rmse(err[~flag]), rmse_flagged=rmse(err[flag]), rmse_missed=rmse(err[an & ~flag])))
    return pd.DataFrame(rows), dict(sets=sets, Z=Z, err=err, labs=labs, thr=eng[0]['thr'])

data_a = S.allen_dataset(ALLEN, CFG_ALLEN['crop'])
E2S, ctx_s = e2e(GS, data_s, CFG_GATE, 'simulated')
E2A, ctx_a = e2e(GA, data_a, CFG_GATE_A, 'Allen')
E2 = pd.concat([E2S, E2A], ignore_index=True)
if len(E2):
    save_table(E2.round(4), 'table08_system_test',
               'End to end test: two random artifacts per held out trace; forecast error (mV, against the clean trace) where the gate accepts or flags')
''')

code(r'''
if ctx_s is not None:
    sets, Z, labs = ctx_s['sets'], ctx_s['Z'], ctx_s['labs']
    thr, thr2 = ctx_s['thr']['0.01'], ctx_s['thr']['0.001']
    def caught(i, l):  # every artifact of the trace flagged at alpha 0.01
        ev = T.events(l)
        return len(ev) == 2 and all((Z['e2e_s'][i][a:b + CFG_GATE['w']] > thr).any() for _, a, b in ev)
    ok = [len(T.events(l)) == 2 and sets['tests'][i]['phenotype'] in ('RS', 'IB', 'CH') for i, l in enumerate(labs)]
    good = [o and caught(i, l) for i, (o, l) in enumerate(zip(ok, labs))]
    k = int(np.argmax(good)) if any(good) else int(np.argmax(ok))
    t, (Vo, lab) = sets['tests'][k], sets['e2e'][k]
    tt = np.arange(len(Vo)) * S.DT
    sc = Z['e2e_s'][k]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.4), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
    for ax in axes:
        for n, (kind, i, j) in enumerate(T.events(lab)):
            ax.axvspan(i * S.DT, j * S.DT, color=shade(GREY, 0.7), lw=0, label='injected artifact' if n == 0 and ax is axes[1] else None)
    axes[0].plot(tt, Vo, color=GREY, lw=0.7, label='observed')
    axes[0].plot(tt, t['V'], color=NAVY, lw=0.7, label='clean')
    axes[0].plot(tt[S.L:], Z['e2e_p'][k], color=ORANGE, lw=0.7, ls='--', label=f'{ENG} forecast')
    for kind, i, j in T.events(lab):
        axes[0].text(i * S.DT, axes[0].get_ylim()[1], KIND_NAME[kind], fontsize=5.5, color=RUST, va='top')
    axes[1].plot(tt, sc, color=NAVY, lw=0.6, label='gate score')
    axes[1].axhline(thr, color=RUST, lw=0.7, ls='--', label='threshold, alpha 0.01')
    axes[1].axhline(thr2, color=RUST, lw=0.7, ls=':', label='threshold, alpha 0.001')
    fl = sc > thr
    axes[1].fill_between(tt, 0, max(sc.max(), thr2) * 1.05, where=fl, color=ORANGE, alpha=0.45, lw=0, label='flagged at alpha 0.01')
    axes[1].set_yscale('symlog', linthresh=1.0)
    axes[0].set_ylabel('V (mV)'); axes[1].set_ylabel('Gate score (mV)'); axes[1].set_xlabel('Time (ms)')
    axes[0].legend(ncol=3, fontsize=5.5, loc='lower right'); axes[1].legend(ncol=3, fontsize=5.5, loc='upper left')
    axes[0].set_title(f"System test on a held out {t['phenotype']} trace, I = {t['amp']}")
    save_fig(fig, 'fig09_system_timeline')

    an = labs[:, S.L:] != ''
    flag = Z['e2e_s'][:, S.L:] > ctx_s['thr']['0.01']
    err = ctx_s['err']
    fig, ax = plt.subplots(figsize=(3.8, 2.6))
    bins = np.logspace(-3, 2.2, 60)
    ax.hist(np.clip(err[~flag], 1e-3, None), bins=bins, color=GREEN, alpha=0.6, density=True, label='accepted')
    ax.hist(np.clip(err[flag], 1e-3, None), bins=bins, color=ORANGE, alpha=0.6, density=True, label='flagged')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('Error against the clean trace (mV)'); ax.set_ylabel('Density'); ax.legend()
    ax.set_title(f'What the gate keeps, alpha 0.01 ({ENG})')
    save_fig(fig, 'fig10_system_error_split')
''')

md('## 5. Real recordings: Allen Cell Types')
code(r'''
on = 500  # onset index inside the full crop
rows = []
for c in META['cells']:
    tr = [t for s in allen_full.values() for t in s if t['specimen'] == c['specimen_id']]
    cnt = Counter(t['split'] for t in tr)
    rate = max(np.sum((t['spikes'] >= on * S.DT) & (t['spikes'] < (on + 6000) * S.DT)) / 0.6 for t in tr)
    rows.append(dict(cell=tr[0]['phenotype'], line=c['line'], cls=tr[0]['cls'], area=c['area'], specimen=c['specimen_id'],
                     sweeps=len(tr), train=cnt['train'], val=cnt['val'], test_inside=cnt['test_interp'],
                     test_outside=cnt['test_extrap'], amps_pA=f"{min(t['amp'] for t in tr)} to {max(t['amp'] for t in tr)}",
                     max_rate_hz=round(float(rate), 1)))
CELLS = pd.DataFrame(rows).sort_values(['cls', 'cell']).reset_index(drop=True)
save_table(CELLS, 'table09_allen_cells', 'Allen Cell Types recordings used (mouse visual cortex, long square sweeps, 10 kHz)')
CLS = dict(zip(CELLS.cell, CELLS.cls))

fig, axes = plt.subplots(4, 4, figsize=(7.0, 5.0), sharex=True)
for ax, cell in zip(axes.flat, CELLS.cell):
    tr = sorted([t for s in allen_full.values() for t in s if t['phenotype'] == cell], key=lambda t: t['amp'])
    t = [x for x in tr if x['split'] == 'val'][0] if any(x['split'] == 'val' for x in tr) else tr[-1]
    tt = (np.arange(len(t['V'])) - on) * S.DT
    ax.plot(tt, t['V'], color=BLUE if CLS[cell] == 'excitatory' else ORANGE, lw=0.4)
    ax.set_title(f"{cell}, {t['amp']} pA", fontsize=6.3)
    ax.set_ylim(-100, 60)
for ax in axes[-1]:
    ax.set_xlabel('Time from onset (ms)')
for ax in axes[:, 0]:
    ax.set_ylabel('V (mV)')
axes[0, 0].legend([Patch(color=BLUE), Patch(color=ORANGE)], ['spiny (excitatory)', 'aspiny (inhibitory)'], fontsize=5.3, loc='lower right')
fig.tight_layout()
save_fig(fig, 'fig11_allen_overview')
''')

code(r'''
RA = load_runs('allen_')
OA, CA = frame(RA, 'one_step'), frame(RA, 'closed_loop')
print({m: len(v) for m, v in RA.items()})
rows = []
for m in ALL:
    d = OA[OA.model == m]
    if not len(d):
        continue
    row = dict(model=name(m))
    for split, lab in (('val', 'validation'), ('test_interp', 'inside'), ('test_extrap', 'outside')):
        g = per_seed(d[d.split == split], 'rmse').iloc[0]
        row[f'RMSE {lab} (mV)'] = pm(g['mean'], g['std'])
    t = d[d.split.isin(TESTSETS)]
    for col, lab, dd in (('mae', 'MAE (mV)', 2), ('r2', 'R2', 3)):  # one step Gamma left out: persistence scores 1 too
        g = per_seed(t, col).iloc[0]
        row[lab] = pm(g['mean'], g['std'], dd)
    rows.append(row)
save_table(pd.DataFrame(rows), 'table10_allen_one_step', 'One step forecasts of recorded cells on held out sweeps (mean ± SD over seeds)')

held_a = OA[OA.split.isin(TESTSETS)]
BEST_A = held_a[held_a.model.isin(S.MODELS)].groupby('model').rmse.mean().idxmin()
stat, p, ranks = friedman(held_a, 'rmse', ALL)
st_a = compare(held_a, 'rmse', BEST_A, [m for m in ALL if m != BEST_A])
st_a.insert(0, 'friedman', f'chi2 = {stat:.1f}, p = {p:.2g}' if np.isfinite(stat) else '')
save_table(st_a.round(4), 'table11_allen_statistics',
           f'Best Allen model ({name(BEST_A)}) against the rest: Wilcoxon on per sweep RMSE averaged over seeds, Holm corrected')
print('mean ranks', {name(k): round(v, 2) for k, v in ranks.items()})

hc = CA[CA.split.isin(TESTSETS)].assign(cls=lambda d: d.phenotype.map(CLS),
                                        rate_err=lambda d: (d.n_pred - d.n_true).abs() / d.n_true.clip(lower=1))
rows = []
for m in ALL:
    for c in ('excitatory', 'inhibitory'):
        d = hc[(hc.model == m) & (hc.cls == c)]
        if not len(d):
            continue
        row = dict(model=name(m), cls=c)
        for col, lab, dd in (('gamma', 'Gamma', 3), ('rate_err', 'rate error', 3), ('rmse', 'RMSE (mV)', 2), ('vr', 'van Rossum', 2)):
            g = per_seed(d, col).iloc[0]
            row[lab] = pm(g['mean'], g['std'], dd)
        rows.append(row)
save_table(pd.DataFrame(rows), 'table12_allen_closed_loop', 'Closed loop runs on held out sweeps of recorded cells, by cell class')
''')

code(r'''
show = [c for c in ('Rorb 1', 'Rbp4 1', 'Pvalb 1', 'Sst 1') if c in CLS]
run0 = [r for r in RA.get(BEST_A, []) if r['job']['seed'] == 0] or RA.get(BEST_A, [])
if show and run0:
    net = load_model(run0[0]['job']['tag'], BEST_A)
    vs_a, is_a = scalers(run0[0])
    pick = []
    for c in show:
        tr = sorted([t for t in data_a['test_interp'] if t['phenotype'] == c], key=lambda t: t['amp'])
        pick.append(tr[len(tr) // 2])
    win = slice(0, min(len(pick[0]['V']), 3500))
    W_A = S.warm_steps(pick)
    # one step: trace on top, residual below, with the persistence residual for scale
    fig, axes = plt.subplots(2 * len(pick), 1, figsize=(7.0, 1.75 * len(pick) + 0.4), sharex=True,
                             gridspec_kw=dict(height_ratios=[2, 1] * len(pick)))
    for k, t in enumerate(pick):
        ax, ar = axes[2 * k], axes[2 * k + 1]
        p = S.one_step(net, t, vs_a, is_a, device)
        tt = (np.arange(len(t['V'])) - on) * S.DT
        c = BLUE if CLS[t['phenotype']] == 'excitatory' else ORANGE
        ax.plot(tt[win], t['V'][win], color=NAVY, lw=0.5, label='recorded')
        ax.plot(tt[win], np.r_[t['V'][:S.L], p][win], color=c, lw=0.5, ls='--', label=f'{name(BEST_A)} one step')
        ax.set_ylabel(f"{t['phenotype']}\n{t['amp']} pA", rotation=0, ha='right', va='center')
        r_eng = np.r_[np.full(S.L, np.nan), p - t['V'][S.L:]]
        r_per = np.r_[np.nan, np.diff(t['V'])] * -1  # persistence error: V[k-1] - V[k]
        ar.plot(tt[win], r_per[win], color=GREY, lw=0.4, label='persistence')
        ar.plot(tt[win], r_eng[win], color=c, lw=0.5, label=name(BEST_A))
        ar.axhline(0, color=NAVY, lw=0.3)
        ar.set_ylabel('error\n(mV)', rotation=0, ha='right', va='center', fontsize=6)
    axes[0].legend(ncol=2, fontsize=5.5, loc='upper right'); axes[1].legend(ncol=2, fontsize=5.5, loc='lower right')
    axes[-1].set_xlabel('Time from onset (ms)')
    axes[0].set_title(f'One step forecast of held out sweeps and its error ({name(BEST_A)}, seed 0)')
    save_fig(fig, 'fig12_allen_one_step')

    fig, axes = plt.subplots(len(pick), 1, figsize=(7.0, 1.3 * len(pick) + 0.4), sharex=True)
    preds = S.rollout(net, pick, vs_a, is_a, device)
    for k, (ax, t) in enumerate(zip(np.atleast_1d(axes), pick)):
        tt = (np.arange(len(t['V'])) - on) * S.DT
        ax.axvspan(tt[0], tt[W_A], color=LIGHT, lw=0, label='warm up (recorded V)')
        ax.plot(tt[win], t['V'][win], color=NAVY, lw=0.5, label='recorded')
        ax.plot(tt[win], preds[k][win], color=BLUE if CLS[t['phenotype']] == 'excitatory' else ORANGE, lw=0.5, ls='--', label='closed loop')
        ax.set_ylabel(f"{t['phenotype']}\n{t['amp']} pA", rotation=0, ha='right', va='center')
    np.atleast_1d(axes)[0].legend(ncol=3, fontsize=5.5, loc='upper right')
    np.atleast_1d(axes)[-1].set_xlabel('Time from onset (ms)')
    np.atleast_1d(axes)[0].set_title(f'Closed loop forecast of held out sweeps ({name(BEST_A)}, seed 0)')
    save_fig(fig, 'fig13_allen_closed_loop')

pc = held_a.groupby(['model', 'phenotype']).rmse.mean().unstack(0)
pc = pc.reindex(CELLS.cell)
fig, ax = plt.subplots(figsize=(7.0, 2.6))
for j, m in enumerate([m for m in ALL if m in pc]):
    ax.scatter(np.arange(len(pc)) + (j - 3.5) * 0.08, pc[m], color=COL[m], marker=MARK[m], s=12, label=name(m), lw=0.6)
ax.set_xticks(range(len(pc))); ax.set_xticklabels(pc.index, rotation=40, ha='right')
nex = int((CELLS.cls == 'excitatory').sum())
ax.axvline(nex - 0.5, color=GREY, lw=0.6, ls=':')
ax.set_ylabel('One step RMSE, held out sweeps (mV)'); ax.set_yscale('log')
ax.set_title('Error per recorded cell (spiny left, aspiny right)')
ax.legend(ncol=4, fontsize=5.5, loc='upper left', bbox_to_anchor=(1.01, 1))
save_fig(fig, 'fig14_allen_per_cell')
''')

code(r'''
dur_s = (len(data_a['train'][0]['V']) - S.warm_steps(data_a['train'])) * S.DT / 1000  # closed loop counts start after the warm up
cl = CA[CA.model == BEST_A].groupby(['phenotype', 'amp', 'split'])[['n_true', 'n_pred']].mean().reset_index()
fig, axes = plt.subplots(4, 4, figsize=(7.0, 5.4))
for ax, cell in zip(axes.flat, CELLS.cell):
    d = cl[cl.phenotype == cell].sort_values('amp')
    ax.plot(d.amp, d.n_true / dur_s, color=NAVY, lw=0.9, marker='o', ms=2, label='recorded')
    ax.plot(d.amp, d.n_pred / dur_s, color=ORANGE, lw=0.9, ls='--', marker='s', ms=2, label=f'{name(BEST_A)} closed loop')
    for _, r in d[d.split.isin(TESTSETS)].iterrows():
        ax.axvspan(r.amp - 4, r.amp + 4, color=shade(ORANGE, 0.8), lw=0, zorder=0)
    ax.set_title(cell, fontsize=6.3)
for ax in axes[-1]:
    ax.set_xlabel('Step current (pA)')
for ax in axes[:, 0]:
    ax.set_ylabel('Rate (Hz)')
axes[0, 0].legend(fontsize=5.0, loc='upper left')
fig.tight_layout()
save_fig(fig, 'fig15_allen_rate_vs_current')

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
for ax, key, title in zip(axes, ('train_mse', 'val_mse'), ('Training loss, Allen', 'Validation loss, Allen')):
    for m in S.MODELS:
        hs = [pd.DataFrame(r['history']).set_index('epoch')[key] for r in RA.get(m, []) if r.get('history')]
        if hs:
            H = pd.concat(hs, axis=1)
            ax.plot(H.index, H.mean(1), color=COL[m], lw=1.0, label=name(m))
            ax.fill_between(H.index, H.min(1), H.max(1), color=COL[m], alpha=0.15, lw=0)
    ax.set_yscale('log'); ax.set_xlabel('Epoch'); ax.set_title(title)
axes[0].set_ylabel('MSE (normalised units)'); axes[1].legend(ncol=2)
save_fig(fig, 'fig16_allen_learning_curves')

if GA:
    EAA = gframe(GA, 'event_auc')
    t = det_table(EAA, 'event_auroc')
    Vd = gframe(GA, 'validity')
    t['false alarm share at 0.01'] = [f"{Vd[(Vd.detector == d) & (Vd.alpha == 0.01)].exceed.mean():.4f}" for d in t.detector]
    save_table(t, 'table13_allen_gate', 'Trust gate on recorded cells: event AUROC per artifact and clean false alarm share at alpha 0.01')
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    im = heat(ax, EAA, 'Event AUROC, Allen recordings')
    fig.colorbar(im, ax=ax, shrink=0.7, label='AUROC')
    save_fig(fig, 'fig17_allen_gate_heatmap')
''')

md('## 6. Ablations behind the design guidelines')
code(r'''
RS_ = load_runs('synth_')
AB = []
for f in sorted(glob.glob(f'{RUNS}/abl_*.json')):
    r = json.load(open(f)); AB.append(r)
for r in RS_.get(ENGINE, []):
    if r['job']['seed'] in ABL_SEEDS:
        AB.append(dict(r, job=dict(r['job'], **BASE)))
ROWS = []
for r in AB:
    j = r['job']
    key = tuple(j[k] for k in ('L', 'hidden', 'layers', 'n_cur'))
    one = pd.DataFrame(r['one_step'])
    clp = pd.DataFrame(r['closed_loop'])
    clp = clp[clp.split == 'test_interp'] if 'split' in clp else clp
    ROWS.append(dict(L=key[0], hidden=key[1], layers=key[2], n_cur=key[3], seed=j['seed'], tag=j['tag'],
                     params=r.get('n_params'), macs=r.get('macs', S.macs(ENGINE, key[1], key[2], key[0])),
                     rmse_val=one[one.split == 'val'].rmse.mean(), rmse_in=one[one.split == 'test_interp'].rmse.mean(),
                     rmse_out=one[one.split == 'test_extrap'].rmse.mean(), gamma_one=one[one.split.isin(TESTSETS)].gamma.mean(),
                     gamma_cl=clp.gamma.mean(), rate_err=((clp.n_pred - clp.n_true).abs() / clp.n_true.clip(lower=1)).mean(),
                     epochs=r.get('epochs_run'), minutes=r.get('train_seconds', np.nan) / 60))
ABF = pd.DataFrame(ROWS)

def bench(net, x, reps, dev):
    with torch.no_grad():
        for _ in range(5):
            net(x)
        if dev == 'cuda':
            torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter(); net(x)
            if dev == 'cuda':
                torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
    return float(np.median(ts))

lat = {}
torch.set_num_threads(1)
for _, r in ABF.drop_duplicates(['L', 'hidden', 'layers', 'n_cur']).iterrows():
    net = load_model(r.tag, ENGINE, int(r.hidden), int(r.layers), int(r.L)).cpu()
    lat[(r.L, r.hidden, r.layers, r.n_cur)] = 1e3 * bench(net, torch.randn(1, int(r.L), 2), 30, 'cpu')
torch.set_num_threads(os.cpu_count())
ABF['cpu_ms'] = [lat[(r.L, r.hidden, r.layers, r.n_cur)] for _, r in ABF.iterrows()]

def axis_of(r):
    diff = [k for k in BASE if r[k] != BASE[k]]
    return (diff[0], r[diff[0]]) if diff else ('base', '')

ABF['axis'], ABF['value'] = zip(*[axis_of(r) for _, r in ABF.iterrows()])
AXN = {'base': 'base', 'L': 'window length', 'hidden': 'hidden units', 'layers': 'layers', 'n_cur': 'training currents'}
g = ABF.groupby(['axis', 'value', 'L', 'hidden', 'layers', 'n_cur'], dropna=False)
rows = []
for k, d in g:
    rows.append(dict(changed=AXN[k[0]], value=k[1], parameters=int(d.params.iloc[0]), MACs=int(d.macs.iloc[0]),
                     **{'RMSE validation': mean_sd(d.rmse_val), 'RMSE inside': mean_sd(d.rmse_in), 'RMSE outside': mean_sd(d.rmse_out),
                        'Gamma closed loop': mean_sd(d.gamma_cl, 3),
                        'rate error': mean_sd(d.rate_err, 3), 'epochs': mean_sd(d.epochs, 1), 'CPU ms': round(d.cpu_ms.mean(), 3)}))
save_table(pd.DataFrame(rows), 'table14_ablation', f'{ENG} design ablation on held out simulated currents (base: L 50, 256 units, 2 layers, 6 currents)')
''')

code(r'''
fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.2), sharey=True)
for ax, k in zip(axes, ('L', 'hidden', 'layers', 'n_cur')):
    d = ABF[(ABF.axis == k) | (ABF.axis == 'base')]
    for col, c, lab in (('rmse_in', BLUE, 'inside'), ('rmse_out', RUST, 'outside')):
        s = d.groupby(k)[col].agg(['mean', 'std'])
        ax.errorbar(s.index, s['mean'], yerr=s['std'].fillna(0), color=c, marker='o', ms=3, lw=0.9, capsize=2, label=lab)
    ax.axvline(BASE[k], color=GREY, lw=0.5, ls=':')
    ax.set_xlabel(AXN[k])
    if k in ('L', 'hidden'):
        ax.set_xscale('log'); ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%g')); ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xticks(sorted(d[k].unique()))
axes[0].set_ylabel('One step RMSE (mV)'); axes[0].legend(fontsize=5.5)
axes[0].set_title('One design choice at a time')
fig.tight_layout()
save_fig(fig, 'fig18_ablation')

s = ABF.groupby(['axis', 'value', 'L', 'hidden', 'layers', 'n_cur'], dropna=False)[['cpu_ms', 'rmse_in']].mean().reset_index()
fig, ax = plt.subplots(figsize=(3.8, 2.8))
for _, r in s.iterrows():
    c = {'base': NAVY, 'L': BLUE, 'hidden': ORANGE, 'layers': GREEN, 'n_cur': PURPLE}[r.axis]
    ax.scatter(r.cpu_ms, r.rmse_in, color=c, s=16, zorder=3)
    ax.annotate(f"{AXN[r.axis].split()[0]} {r.value}" if r.axis != 'base' else 'base', (r.cpu_ms, r.rmse_in), xytext=(3, 2),
                textcoords='offset points', fontsize=5.0)
ss = s.sort_values('cpu_ms')
front = ss[ss.rmse_in <= ss.rmse_in.cummin()]
ax.plot(front.cpu_ms, front.rmse_in, color=GREY, lw=0.7, ls='--', zorder=1)
ax.set_xscale('log'); ax.set_xlabel('CPU latency per window, one thread (ms)'); ax.set_ylabel('RMSE inside (mV)')
ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%g')); ax.xaxis.set_minor_formatter(mticker.FormatStrFormatter('%g'))
ax.set_title('Accuracy against cost, dashed line is the front')
save_fig(fig, 'fig19_ablation_pareto')
''')

md('## 7. Deployment cost')
code(r'''
BATCH = [1, 8, 64, 512, 4096] if not SMOKE else [1, 64]
RS_all = {**RS_, **load_runs('base_')}
rows = []
for m in S.MODELS:
    if not RS_all.get(m):
        continue
    net = load_model(f'synth_{m}_s{RS_all[m][0]["job"]["seed"]}', m)
    devs = (['cuda'] if device == 'cuda' else []) + ['cpu']
    for dev in devs:
        n = net if dev == device else copy.deepcopy(net).to(dev)
        for b in BATCH:
            sec = bench(n, torch.randn(b, S.L, 2, device=dev), 20 if b < 512 else 8, dev)
            rows.append(dict(model=name(m), device=dev, batch=b, latency_ms=1e3 * sec, windows_per_s=b / sec,
                             channels_10kHz=b / sec / 1e4))
DEP = pd.DataFrame(rows)
save_table(DEP.round(4), 'table15_deployment', 'Measured latency and throughput; channels at 10 kHz is how many streams one device keeps up with')

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
for m in S.MODELS:
    for dev, ls in (('cuda', '-'), ('cpu', '--')):
        d = DEP[(DEP.model == name(m)) & (DEP.device == dev)]
        if len(d):
            axes[0].plot(d.batch, d.latency_ms, color=COL[m], ls=ls, marker=MARK[m], ms=2.5, lw=0.9,
                         label=f'{name(m)}' if dev == DEP.device.iloc[0] else None)
            axes[1].plot(d.batch, d.channels_10kHz, color=COL[m], ls=ls, marker=MARK[m], ms=2.5, lw=0.9)
axes[1].axhline(1, color=RUST, lw=0.6, ls=':')
for ax in axes:
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Batch (windows per call)')
axes[0].set_ylabel('Latency per call (ms)'); axes[1].set_ylabel('Channels served at 10 kHz')
axes[0].set_title('Latency (solid GPU, dashed CPU)'); axes[1].set_title('Real time capacity')
axes[0].legend(fontsize=5.3, ncol=2)
save_fig(fig, 'fig20_deployment')
''')

md('## 8. Verification protocol: pass or fail before deployment')
code(r'''
OS_, CS_ = frame(RS_all, 'one_step'), frame(RS_all, 'closed_loop')
def protocol(O, C, G, label):
    rows = []
    held = O[O.split.isin(TESTSETS)]
    arx = held[held.model == 'ARX'].rmse.mean()
    Ev = gframe(G, 'event_auc') if G else pd.DataFrame(columns=['detector', 'kind', 'event_auroc'])
    Vd = gframe(G, 'validity') if G else pd.DataFrame(columns=['detector', 'alpha', 'exceed', 'exceed_test_interp'])
    anyk = Ev[Ev.kind == 'any']
    classic = anyk[anyk.detector.isin(list(DNAME.values()))].groupby('detector').event_auroc.mean()
    best_classic = classic.max() if len(classic) else np.nan
    for m in S.MODELS:
        o = held[held.model == m]
        c = C[(C.model == m) & C.split.isin(TESTSETS)]
        if not len(o):
            continue
        r_in, r_out = O[(O.model == m) & (O.split == 'test_interp')].rmse.mean(), O[(O.model == m) & (O.split == 'test_extrap')].rmse.mean()
        au = anyk[anyk.detector == name(m)].event_auroc.mean()
        fa = Vd[(Vd.detector == name(m)) & (Vd.alpha == 0.01)].exceed_test_interp.mean() / 0.01
        ch = DEP[DEP.model == name(m)].channels_10kHz.max() if len(DEP) else np.nan
        checks = {f"one step RMSE / ARX <= {VERIFY['arx_ratio']:g}": (o.rmse.mean() / arx, o.rmse.mean() / arx <= VERIFY['arx_ratio']),
                  f"outside / inside RMSE <= {VERIFY['out_in_ratio']:g}": (r_out / r_in, r_out / r_in <= VERIFY['out_in_ratio']),
                  f"gate AUROC - best classic >= {VERIFY['gate_margin']:g}": (au - best_classic, au - best_classic >= VERIFY['gate_margin']),
                  f"false alarms inside / alpha <= {VERIFY['alarm_ratio']:g}": (fa, fa <= VERIFY['alarm_ratio']),
                  f"channels at 10 kHz >= {VERIFY['channels']:g}": (ch, ch >= VERIFY['channels'])}
        row = dict(data=label, model=name(m))
        for k, (v, ok) in checks.items():
            row[k] = 'n/a' if not np.isfinite(v) else f"{v:.3g} {'PASS' if ok else 'FAIL'}"
        row['passed'] = f"{sum(np.isfinite(v) and bool(ok) for v, ok in checks.values())} of {len(checks)}"
        g = c.gamma.mean()
        row['closed loop Gamma (reported only)'] = 'n/a' if not np.isfinite(g) else f'{g:.3g} INFO'
        rows.append(row)
    return rows

PROT = pd.DataFrame(protocol(OS_, CS_, GS, 'simulated') + protocol(OA, CA, GA, 'Allen'))
save_table(PROT, 'table16_verification', 'Offline verification protocol for one step forecasting with a trust gate; values are means over seeds and held out traces; closed loop is reported, not required')

checks = [c for c in PROT.columns if c not in ('data', 'model', 'passed')]
fig, ax = plt.subplots(figsize=(7.0, 0.32 * len(PROT) + 1.0))
for i, r in PROT.iterrows():
    for j, c in enumerate(checks):
        v = r[c]
        col = LIGHT if v == 'n/a' or v.endswith('INFO') else shade(GREEN, 0.5) if v.endswith('PASS') else shade(RUST, 0.55)
        ax.add_patch(Rectangle((j, i), 0.96, 0.9, fc=col, ec='none'))
        ax.text(j + 0.48, i + 0.45, v.split()[0], ha='center', va='center', fontsize=5.4)
ax.set_xlim(0, len(checks)); ax.set_ylim(len(PROT), 0)
ax.set_xticks(np.arange(len(checks)) + 0.48); ax.set_xticklabels(checks, rotation=25, ha='right')
ax.set_yticks(np.arange(len(PROT)) + 0.45); ax.set_yticklabels([f'{r.data}, {r.model}' for _, r in PROT.iterrows()])
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
ax.set_title('Verification protocol (green pass, rust fail, grey reported only)')
save_fig(fig, 'fig21_verification')
''')

code(r'''
def near_best(axis, col='rmse_in', tol=0.10):
    d = ABF[(ABF.axis == axis) | (ABF.axis == 'base')].groupby(axis)[col].mean().sort_index()
    if not len(d):
        return None, None
    ok = d[d <= d.min() * (1 + tol)]
    return ok.index.min(), d

rows = []
for axis, text in (('L', 'shortest window within 10% of the best held out RMSE'),
                   ('hidden', 'narrowest engine within 10% of the best'),
                   ('layers', 'fewest layers within 10% of the best'),
                   ('n_cur', 'fewest training currents within 10% of the best')):
    v, d = near_best(axis)
    if d is not None:
        rows.append(dict(guideline=AXN[axis], suggestion=f'{v}', rule=text,
                         evidence='; '.join(f'{k}: {x:.2f} mV' for k, x in d.items())))
if GS:
    Vd = gframe(GS, 'validity')
    v = Vd[(Vd.detector == ENG)].groupby('alpha')[['exceed_test_interp', 'exceed_test_extrap']].mean()
    rows.append(dict(guideline='gate alpha', suggestion='0.01 inside the trained range',
                     rule='observed false alarm share against the target alpha',
                     evidence='; '.join(f'alpha {a:g}: inside {r.exceed_test_interp:.4f}, outside {r.exceed_test_extrap:.4f}' for a, r in v.iterrows())))
    Ev = gframe(GS, 'event_auc')
    e = Ev[Ev.kind != 'any'].groupby(['detector', 'kind']).event_auroc.mean().unstack()
    best = e.idxmax()
    rows.append(dict(guideline='gate score', suggestion='; '.join(f'{KIND_NAME[k]}: {d}' for k, d in best.items()),
                     rule='best detector per artifact (event AUROC)', evidence=''))
save_table(pd.DataFrame(rows), 'table17_guidelines', 'Design guidelines read off the ablations and the gate results')
''')

md('## 9. Save everything')
code(r'''
for f in glob.glob(f'{RUNS}/*.lock') + glob.glob(f'{RUNS}/jobs_*.json'):
    os.remove(f)
summary_txt = dict(mode='smoke' if SMOKE else 'full', minutes=round((time.time() - T_START) / 60, 1), engine=ENGINE,
                   best_allen_model=BEST_A, figures=len(glob.glob(f'{FIGS}/*.pdf')), tables=len(glob.glob(f'{TABS}/*.csv')),
                   seeds=SEEDS, gate_seeds=GATE_SEEDS, ablation_seeds=ABL_SEEDS, cfg_synthetic=CFG_SYN, cfg_allen=CFG_ALLEN,
                   cfg_gate=CFG_GATE, horizon=HORIZON, verify=VERIFY)
json.dump(summary_txt, open(f'{OUT}/summary.json', 'w'), indent=1)
zip_path = shutil.make_archive(OUT + '_results', 'zip', OUT)
print(summary_txt)
print(zip_path, f'{os.path.getsize(zip_path) / 1e6:.1f} MB')
display(FileLink(os.path.relpath(zip_path, WORK)))
''')

nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(
    kernelspec=dict(display_name='Python 3', language='python', name='python3'),
    language_info=dict(name='python'), kaggle=dict(accelerator='gpu', isInternetEnabled=False, isGpuEnabled=True)),
    cells=[])
for i, (kind, src) in enumerate(cells):
    c = dict(cell_type=kind, metadata={}, source=src.splitlines(keepends=True), id=f'c{i:02d}')
    if kind == 'code':
        c.update(execution_count=None, outputs=[])
    nb['cells'].append(c)
json.dump(nb, open(sys.argv[1], 'w'), indent=1)
print('cells', len(cells))
