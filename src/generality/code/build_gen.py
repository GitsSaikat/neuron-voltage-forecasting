"""Builds a generality notebook for one data set: python build_gen.py adex|m1 out.ipynb
Same core experiments as notebooks 1 to 3 (training, one step benchmark, trust gate, fine tuning, horizon
benchmark, verification), then a summary across every data set whose results are attached."""
import json, sys, os

D, OUTFILE = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.join(HERE, '..', '..', 'kaggle', 'code')
TITLE = {'adex': 'Notebook 4: a second simulator (AdEx)', 'm1': 'Notebook 5: a second real data set (mouse motor cortex)',
         'allen': 'Notebook 6: Allen recordings rebuilt without the zero phase filter'}[D]
cells = []
md = lambda s: cells.append(('markdown', s.strip('\n')))
code = lambda s: cells.append(('code', s.strip('\n')))

if D == 'adex':
    md(f'''
# {TITLE}

Does the system still work when the neurons come from a different model? The adaptive exponential integrate and fire
model (AdEx; Brette and Gerstner 2005) has an exponential spike onset and a slow adaptation current, so its
voltage traces differ in shape and timing from the Izhikevich traces of notebooks 1 to 3. Six firing patterns of
Naud et al. (2008) run under the same 160 ms step protocol and the same current splits (train 4 to 14, held out 5,
9, 11 inside and 17, 20, 25 outside the range); the current is in units of each pattern's published current / 10.

The same experiments as before, through the same code: six models and five seeds plus ARX and persistence,
one step accuracy with Holm corrected tests, input noise, the trust gate with conformal thresholds, noisy input
fine tuning, the horizon benchmark (0.1 to 50 ms) and the verification protocol. The last section puts every
attached data set side by side.

How to run on Kaggle: GPU on (T4 x2), Internet off. Nothing has to be attached. Optional: the outputs of notebooks
1, 2 and 3 and notebook 5 (for the summary across data sets), and an earlier version of this notebook (to resume).
Run once with `SMOKE = True`, then set `SMOKE = False` and use Save Version, Save & Run All (about 3 h).
Everything lands in `/kaggle/working/gen_adex`, and the last cell zips it.
''')
elif D == 'allen':
    md(f'''
# {TITLE}

The Allen sweeps of notebooks 2 and 3 were resampled with a zero phase FIR filter (scipy decimate), which reaches about
1.2 ms into the future, so a sample could carry part of an upcoming spike. This notebook reruns the Allen case on the
same 16 cells, 149 sweeps and splits, resampled causally (each 0.1 ms tick takes the latest raw sample at or before it),
through exactly the protocol of notebook 5: six models and five seeds plus ARX and persistence, one step accuracy with
Holm corrected tests, the trust gate, noisy input fine tuning and the horizon benchmark on three seeds, and the
verification protocol. Its Allen results replace those of notebooks 2 and 3 in the summary across data sets.

How to run on Kaggle: GPU on (T4 x2), Internet off. Attach the `spike-eswa-allen-causal` dataset (required; the old
`spike-eswa-allen` is refused). Optional: the outputs of notebooks 1 to 5 (for the summary), and an earlier version of
this notebook (to resume). Run once with `SMOKE = True`, then set `SMOKE = False` and use Save Version, Save & Run All
(about 6 to 7 h). Everything lands in `/kaggle/working/gen_allen`, and the last cell zips it.
''')
else:
    md(f'''
# {TITLE}

Does the system work on recordings from another lab, another cortical area and another rig? Fourteen neurons from
mouse primary motor cortex (Scala et al. 2021, Patch-seq, DANDI 000008, CC BY 4.0), two per transcriptomic family
(Pvalb, Sst, Vip, Lamp5 interneurons; IT, PT, CT pyramidal cells), 600 ms current steps recorded at 25 kHz and
resampled to 10 kHz. Within each cell, nine suprathreshold steps 40 pA apart are split as for the Allen data:
four plus one subthreshold step for training, one for validation, three held out inside and the highest outside.

Core benchmark and faithfulness checks only, through the same code as notebooks 2 and 3: six models and five seeds
plus ARX and persistence, one step accuracy with Holm corrected tests, the trust gate, noisy input fine tuning and the
horizon benchmark on three seeds, and the verification protocol. The last section puts every attached data set
side by side.

How to run on Kaggle: GPU on (T4 x2), Internet off. Attach the `spike-eswa-m1` dataset (required). Optional: the
outputs of notebooks 1 to 4 (for the summary), and an earlier version of this notebook (to resume).
Run once with `SMOKE = True`, then set `SMOKE = False` and use Save Version, Save & Run All (about 6 to 7 h).
Everything lands in `/kaggle/working/gen_m1`, and the last cell zips it.
''')

code(r'''
SMOKE = True  # False for the full run
D = '__D__'

import os, sys, glob, json, time, shutil, platform, warnings
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch, Rectangle
from IPython.display import display, FileLink
warnings.filterwarnings('ignore')
T_START = time.time()

KAGGLE = os.path.exists('/kaggle/working')
WORK = '/kaggle/working' if KAGGLE else os.path.abspath('work')
INPUT = '/kaggle/input' if KAGGLE else os.path.abspath('input')
OUT = os.path.join(WORK, f'gen_{D}' + ('_smoke' if SMOKE else ''))
RUNS, FIGS, TABS, OTHER = (os.path.join(OUT, d) for d in ('runs', 'figures', 'tables', 'other'))
for d in (RUNS, FIGS, TABS, OTHER):
    os.makedirs(d, exist_ok=True)
os.chdir(WORK)

n_gpus = torch.cuda.device_count()
device = 'cuda' if n_gpus else 'cpu'
print('python', platform.python_version(), '| torch', torch.__version__, '| numpy', np.__version__, '| pandas', pd.__version__)
print('gpus:', [torch.cuda.get_device_name(i) for i in range(n_gpus)] or 'none, using cpu')
print('data set:', D, '| mode:', 'smoke' if SMOKE else 'full', '| output:', OUT)

DDIR = None
if D == 'm1':
    hits = sorted(glob.glob(f'{INPUT}/**/m1_sweeps.npz', recursive=True))
    assert hits, 'attach the spike-eswa-m1 dataset (m1_sweeps.npz and m1_meta.json)'
    DDIR = os.path.dirname(hits[0])
    assert os.path.exists(f'{DDIR}/m1_meta.json'), 'm1_meta.json missing next to m1_sweeps.npz'
    meta = json.load(open(f'{DDIR}/m1_meta.json'))
    print('motor cortex sweeps:', DDIR, '|', len(meta['traces']), 'sweeps from', len(meta['cells']), 'cells')
if D == 'allen':
    hits = [os.path.dirname(f) for f in sorted(glob.glob(f'{INPUT}/**/allen_meta.json', recursive=True))]
    hits = [h for h in hits if json.load(open(f'{h}/allen_meta.json')).get('resample') == 'causal' and os.path.exists(f'{h}/allen_sweeps.npz')]
    assert hits, 'attach the spike-eswa-allen-causal dataset (the old spike-eswa-allen was resampled with a zero phase filter)'
    DDIR = hits[0]
    meta = json.load(open(f'{DDIR}/allen_meta.json'))
    print('Allen sweeps (causal):', DDIR, '|', len(meta['traces']), 'sweeps from', len(meta['cells']), 'cells')

# an earlier version of this notebook can be attached to resume: finished runs are skipped
n = 0
for f in sorted(glob.glob(f'{INPUT}/**/gen_{D}/runs/*.json', recursive=True)):
    if os.path.basename(f).startswith('jobs_'):
        continue
    for ext in ('.json', '.pt', '_scores.npz'):
        src, dst = f[:-5] + ext, os.path.join(RUNS, os.path.basename(f)[:-5] + ext)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst)
    n += 1
print('finished runs from an earlier version:', n)

# optional, for the summary across data sets: result files (no weights) of the other notebooks
SRC = {'nb1': 'Izhikevich', 'nb2': 'Izhikevich and Allen', 'nb3': 'Izhikevich and Allen', 'gen_adex': 'AdEx', 'gen_m1': 'motor cortex',
       'gen_allen': 'Allen, causal'}
for nb in SRC:
    if nb == f'gen_{D}':
        continue
    fs = [f for f in glob.glob(f'{INPUT}/**/{nb}/runs/*.json', recursive=True)
          if os.path.basename(f).split('_')[0] in ('synth', 'base', 'allen', 'gate', 'hz', 'adex', 'm1')]
    os.makedirs(f'{OTHER}/{nb}', exist_ok=True)
    for f in fs:
        shutil.copy(f, f'{OTHER}/{nb}/')
    print(f'{nb} ({SRC[nb]}):', f'{len(fs)} result files' if fs else 'not attached')
''')

md('Shared code, written to files so background workers can import it. `spikelab`, `nb2_tasks` and `nb3_tasks` are the files of notebooks 1 to 3, unchanged.')
code('%%writefile spikelab.py\n' + open(os.path.join(SHARED, 'spikelab.py')).read())
code('%%writefile nb2_tasks.py\n' + open(os.path.join(SHARED, 'nb2_tasks.py')).read())
code('%%writefile nb3_tasks.py\n' + open(os.path.join(SHARED, 'nb3_tasks.py')).read())
code('%%writefile gen_tasks.py\n' + open(os.path.join(HERE, 'gen_tasks.py')).read())

code(r'''
import importlib
sys.path.insert(0, WORK)
import spikelab as S, nb2_tasks as G, nb3_tasks as F, gen_tasks as T
for mod in (S, G, F, T):
    importlib.reload(mod)
from scipy.stats import wilcoxon, friedmanchisquare, rankdata
SCRIPT, TASKS = os.path.abspath('spikelab.py'), os.path.abspath('gen_tasks.py')

ENGINE = 'GRU'
MODELS, SEEDS, GATE_SEEDS = list(S.MODELS), [0, 1, 2, 3, 4], [0, 1, 2]
FT_SEEDS = SEEDS if D == 'adex' else [0, 1, 2]  # fine tuning and horizon jobs on real sweeps are long
if D == 'adex':
    CFG = dict(epochs=80, patience=15, stride=2, stride_val=4, bs=64, sigmas=[1, 2.5, 5, 10, 20])
else:
    CFG = dict(epochs=60, patience=10, stride=4, stride_val=8, bs=128, crop=[500, 7000], sigmas=[1, 2.5, 5, 10])
CFG_GATE = dict(repeats=4, dose_repeats=2, scales=[0.25, 0.5, 1.0, 1.5], w=10, stride=CFG['stride'], if_fit=50000)
CFG_FT = dict(sigmas=[0.5, 1.0, 2.0], epochs=4, lr=3e-4, bs=CFG['bs'], stride=CFG['stride'], one_step_slack=0.25)
CFG_HZ = dict(stride=CFG['stride'])
HORIZON = 10  # samples ahead for the second gate score (1 ms)
VERIFY = dict(arx_ratio=0.5, out_in_ratio=2.0, gate_margin=0.1, alarm_ratio=2.0)
PER_GPU = 2
if SMOKE:
    MODELS, SEEDS, GATE_SEEDS, FT_SEEDS = ['GRU', 'MLP'], [0, 1], [0], [0]
    CFG.update(epochs=2, patience=2, stride=25, stride_val=50, sigmas=[2.5, 10])
    CFG_GATE.update(repeats=1, dose_repeats=1, scales=[0.5, 1.0], if_fit=10000, every=4, stride=25)
    CFG_FT.update(sigmas=[1.0], epochs=1, stride=25)
    CFG_HZ.update(max_traces=2, stride=25)
    HORIZON = 2
    if D != 'adex':
        CFG['crop'] = [500, 2500]
if D != 'adex':
    for c in (CFG_GATE, CFG_FT, CFG_HZ):
        c['crop'] = CFG['crop']
KW = dict(data=D, **({f'{D}_dir': DDIR} if D != 'adex' else {}))
DNAME_DATA = {'synth': 'Izhikevich', 'allen': 'Allen', 'adex': 'AdEx', 'm1': 'Motor cortex'}
HERE_NAME = DNAME_DATA[D]
print('models', MODELS, '| seeds', SEEDS, '| gate seeds', GATE_SEEDS, '| fine tuning seeds', FT_SEEDS)
print('training', CFG); print('gate', CFG_GATE); print('fine tuning', CFG_FT)

NAVY, BLUE, ORANGE, RUST, GREY, LIGHT, SKY, PURPLE, GREEN = '#2C3E50', '#2E86C1', '#E67E22', '#A04000', '#95A5A6', '#F4F6F7', '#5DADE2', '#7D3C98', '#1E8449'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7,
                     'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.3, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left', 'axes.edgecolor': NAVY, 'axes.labelcolor': NAVY,
                     'xtick.color': NAVY, 'ytick.color': NAVY, 'text.color': NAVY, 'legend.frameon': False})
COL = {'LSTM': BLUE, 'GRU': ORANGE, 'RNN': GREEN, 'StabRNN': PURPLE, 'TCN': RUST, 'MLP': SKY, 'ARX': GREY, 'Persistence': '#BFC9CA'}
MARK = {'LSTM': 'o', 'GRU': 's', 'RNN': '^', 'StabRNN': 'v', 'TCN': 'D', 'MLP': 'P', 'ARX': 'x', 'Persistence': '+'}
DCOLS = {'Izhikevich': NAVY, 'AdEx': BLUE, 'Allen': ORANGE, 'Motor cortex': RUST}
ALL = MODELS + ['ARX', 'Persistence']
name = lambda m: S.NAMES.get(m, m)
lab = lambda m, v: name(m) if v in ('', 'base') or m in ('ARX', 'Persistence') else f'{name(m)}, tuned'
ms = lambda h: h * S.DT
KIND_NAME = {'spike_drop': 'Dropped spike', 'spike_insert': 'Inserted spike', 'amp_scale': 'Shrunk spike',
             'flatline': 'Flat line', 'drift': 'Baseline drift', 'noise_burst': 'Noise burst', 'any': 'Any'}
DNAME = {'ARX': 'ARX residual', 'Persistence': 'Persistence residual', 'zscore': 'Rolling z score', 'iforest': 'Isolation forest'}
ENG, ENG_AHEAD = name(ENGINE), f'{name(ENGINE)}, {HORIZON * S.DT:g} ms ahead'
DET_ORDER = [name(m) for m in S.MODELS] + [ENG_AHEAD] + list(DNAME.values())
DCOL = {**{name(m): COL[m] for m in S.MODELS}, ENG_AHEAD: NAVY, 'ARX residual': GREY, 'Persistence residual': '#BFC9CA',
        'Rolling z score': '#7F8C8D', 'Isolation forest': '#B9770E'}
DLS = {ENG_AHEAD: '--', 'ARX residual': '--', 'Persistence residual': ':', 'Rolling z score': '-.', 'Isolation forest': (0, (3, 1, 1, 1, 1, 1))}
TESTSETS = tuple(s for s in S.TESTS)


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
    x = pd.Series(x, dtype=float).dropna()
    return pm(x.mean(), x.std(ddof=1) if len(x) > 1 else np.nan, d) if len(x) else ''


def per_seed(df, col, by=('model',)):
    """Mean over traces within each seed, then mean and SD over seeds."""
    s = df.groupby(list(by) + ['seed'], dropna=False)[col].mean().reset_index()
    return s.groupby(list(by))[col].agg(['mean', 'std'])


def holm(p):
    p = np.asarray(p, float)
    order, out, run = np.argsort(p), np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i])
        out[i] = min(1.0, run)
    return out


def paired(a, b):
    """Wilcoxon signed rank on matched values, with the matched pairs rank biserial r (negative: a lower)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    if len(d) < 6 or np.allclose(d, 0):
        return np.nan, np.nan, len(d)
    nz = d[d != 0]
    rk = rankdata(np.abs(nz))
    return float(wilcoxon(d).pvalue), float((rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum()), len(d)


def load_json(tag, folder=None):
    f = f'{folder or RUNS}/{tag}.json'
    return json.load(open(f)) if os.path.exists(f) else None


def load_net(tag, m):
    if m == 'Persistence':
        return S.Persistence().to(device).eval()
    net = S.ARX() if m == 'ARX' else S.make_model(m)[0]
    net.load_state_dict(torch.load(f'{RUNS}/{tag}.pt', map_location=device))
    return net.to(device).eval()


def scalers(run):
    return S.Scaler(**run['scaler_v']), S.Scaler(**run['scaler_i'])


def job(task, tag, **kw):
    return dict(task=task, tag=tag, tasks=TASKS, **kw)


def get_data():
    return T.dataset(dict(KW, cfg=CFG))

DATA = get_data()
PHEN = list(dict.fromkeys(t['phenotype'] for s in DATA for t in DATA[s]))
print({s: len(v) for s, v in DATA.items()}, '| groups:', PHEN)
''')

# ------------------------------------------------------------------ 1. data
md('## 1. Data')
code(r'''
SPLIT_NAME = {'train': 'training', 'val': 'validation', 'test_interp': 'held out, inside', 'test_extrap': 'held out, outside',
              'test_far': 'held out, far'}
if D == 'adex':
    rows = []
    for n, p in T.ADEX.items():
        C, gL, EL, VT, DT_, a, tw, b, Vr, In = p
        sp = {s: int(np.mean([len(t['spikes']) for t in DATA[s] if t['phenotype'] == n])) for s in ('train', 'test_interp', 'test_extrap')}
        rows.append({'pattern': n, 'C (pF)': C, 'gL (nS)': gL, 'EL (mV)': EL, 'VT (mV)': VT, 'DeltaT (mV)': DT_, 'a (nS)': a,
                     'tau_w (ms)': tw, 'b (pA)': b, 'Vr (mV)': Vr, 'I at 10 (pA)': In,
                     'spikes, training': sp['train'], 'spikes, inside': sp['test_interp'], 'spikes, outside': sp['test_extrap']})
    save_table(pd.DataFrame(rows), 'table01_data', 'AdEx firing patterns (Naud et al. 2008, Table 1) and mean spike counts per trace in each split')
elif D == 'allen':
    rows = []
    for c in meta['cells']:
        tr = [t for s in DATA for t in DATA[s] if t['specimen'] == c['specimen_id']]
        rows.append(dict(cell=tr[0]['phenotype'], **{'Cre line': c['line'], 'area': c['area'], 'class': tr[0]['cls'],
                         'steps (pA)': f"{min(t['amp'] for t in tr):g} to {max(t['amp'] for t in tr):g}", 'sweeps': len(tr),
                         'spikes per sweep': f"{np.mean([len(t['spikes']) for t in tr]):.1f}"}))
    save_table(pd.DataFrame(rows), 'table01_data', 'Allen Cell Types cells used (mouse visual cortex), sweeps resampled causally')
else:
    rows = []
    for c in meta['cells']:
        tr = [t for s in DATA for t in DATA[s] if t['specimen'] == c['specimen_id']]
        rows.append(dict(cell=tr[0]['phenotype'], family=c['line'], **{'transcriptomic type': c['rna_type'], 'confidence': c['rna_conf'],
                         'layer': c['layer'], 'class': tr[0]['cls'], 'steps (pA)': f"{min(t['amp'] for t in tr):g} to {max(t['amp'] for t in tr):g}",
                         'sweeps': len(tr), 'spikes per sweep': f"{np.mean([len(t['spikes']) for t in tr]):.1f}"}))
    save_table(pd.DataFrame(rows), 'table01_data', 'Mouse motor cortex cells used (Scala et al. 2021, DANDI 000008), two per transcriptomic family')

rows = []
for s, v in DATA.items():
    if v:
        rows.append(dict(split=SPLIT_NAME[s], traces=len(v), currents=', '.join(f'{a:g}' for a in sorted({t['amp'] for t in v})) if D == 'adex' else 'per cell',
                         samples=sum(len(t['V']) for t in v), spikes=sum(len(t['spikes']) for t in v)))
save_table(pd.DataFrame(rows), 'table02_splits', 'Splits by step current; every held out current is unseen in training')
''')

code(r'''
t0_ms = 0 if D == 'adex' else -50
pick_amp = (lambda ts: [x for x in ts if x['amp'] in (6, 11, 20)]) if D == 'adex' else (lambda ts: sorted(ts, key=lambda x: x['amp'])[1::3][:3])
fig, axes = plt.subplots(len(PHEN), 3, figsize=(7.0, 0.75 * len(PHEN) + 0.5), sharex=True, squeeze=False)
for i, p in enumerate(PHEN):
    ts = pick_amp(sorted([t for s in DATA for t in DATA[s] if t['phenotype'] == p], key=lambda x: x['amp']))
    for j, t in enumerate(ts[:3]):
        ax = axes[i, j]
        tt = np.arange(len(t['V'])) * S.DT + t0_ms
        ax.plot(tt, t['V'], color=NAVY, lw=0.4)
        ax.text(0.99, 0.95, f"{t['amp']:g}" + ('' if D == 'adex' else ' pA'), transform=ax.transAxes, ha='right', va='top', fontsize=5.5)
        ax.set_yticks([])
        if j == 0:
            ax.set_ylabel(p, rotation=0, ha='right', va='center', fontsize=6, fontweight='bold')
    for j in range(len(ts), 3):
        axes[i, j].axis('off')
for ax in axes[-1]:
    ax.set_xlabel('Time (ms)' if D == 'adex' else 'Time from onset (ms)')
fig.suptitle(f'{HERE_NAME}: membrane potential at three step currents', fontsize=7.5, color=NAVY, x=0.01, ha='left')
fig.subplots_adjust(hspace=0.15, wspace=0.05)
save_fig(fig, 'fig01_data_overview')

fig, ax = plt.subplots(figsize=(4.4, 2.6))
dur = (S.STEP[1] if D == 'adex' else 600) / 1000
for k, p in enumerate(PHEN):
    ts = sorted([t for s in DATA for t in DATA[s] if t['phenotype'] == p], key=lambda x: x['amp'])
    x = [t['amp'] for t in ts]
    y = [len(t['spikes']) / dur for t in ts]
    c = plt.cm.tab10(k % 10) if D == 'adex' else plt.cm.tab20(k % 20)
    ax.plot(x, y, color=c, marker='o', ms=2, lw=0.8, label=p)
    for t, xx, yy in zip(ts, x, y):
        if t['split'] != 'train':
            ax.scatter(xx, yy, s=14, facecolors='none', edgecolors=NAVY, lw=0.5, zorder=3)
ax.set_xlabel('Step current' + (' (units of nominal / 10)' if D == 'adex' else ' (pA)')); ax.set_ylabel('Rate (Hz)')
ax.set_title(f'{HERE_NAME}: rate against current (rings: not used for training)')
ax.legend(fontsize=5, ncol=2 if len(PHEN) > 8 else 1, loc='upper left', bbox_to_anchor=(1.01, 1))
save_fig(fig, 'fig02_rate_vs_current')
''')

# ------------------------------------------------------------------ 2. training
md('## 2. Training: six models, seeds, two baselines')
code(r'''
jobs = [job('train', f'{D}_{m}_s{s}', model=m, seed=s, cfg=CFG, **KW) for s in SEEDS for m in MODELS]
jobs += [job('train', f'{D}_{m}', model=m, seed=0, cfg=CFG, **KW) for m in ('ARX', 'Persistence')]
order = {'LSTM': 0, 'GRU': 1, 'StabRNN': 2, 'RNN': 3, 'TCN': 4, 'MLP': 5, 'ARX': 6, 'Persistence': 7}
jobs.sort(key=lambda j: order[j['model']])  # longest first
print(len(jobs), 'training jobs')
S.launch(jobs, RUNS, SCRIPT, n_gpus, PER_GPU)

def load_runs():
    R = {}
    for m in ALL:
        tags = [f'{D}_{m}'] if m in ('ARX', 'Persistence') else [f'{D}_{m}_s{s}' for s in SEEDS]
        rs = [r for r in (load_json(t) for t in tags) if r]
        if rs:
            R[m] = rs
    return R

def frame(R, key):
    return pd.DataFrame([dict(model=m, seed=r['job'].get('seed'), **x) for m, runs in R.items() for r in runs for x in r[key]])

R = load_runs()
O, CL = frame(R, 'one_step'), frame(R, 'closed_loop')
NZ = frame(R, 'noise')
print({m: len(v) for m, v in R.items()}, '| one step rows', len(O))
mins = [r.get('job_seconds', 0) / 60 for rs in R.values() for r in rs]
print(f'training used {sum(mins):.0f} worker minutes')
''')

code(r'''
rows = []
for m in MODELS:
    rs = R.get(m, [])
    if rs:
        rows.append(dict(model=name(m), parameters=f"{rs[0]['n_params']:,}", epochs=mean_sd([r['epochs_run'] for r in rs], 1),
                         **{'best validation MSE (x1e-4)': mean_sd([1e4 * r['best_val_mse'] for r in rs], 2),
                            'minutes': mean_sd([r['train_seconds'] / 60 for r in rs], 1)}))
save_table(pd.DataFrame(rows), 'table03_training', 'Model size and training (mean ± SD over seeds; early stopping on validation MSE)')

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
for ax, key, nm in zip(axes, ('train_mse', 'val_mse'), ('training', 'validation')):
    for m in MODELS:
        for k, r in enumerate(R.get(m, [])):
            h = pd.DataFrame(r['history'])
            ax.plot(h.epoch, h[key], color=COL[m], lw=0.6, alpha=0.8, label=name(m) if k == 0 else None)
    ax.set_yscale('log'); ax.set_xlabel('Epoch'); ax.set_title(f'{HERE_NAME}: {nm} MSE (scaled units)')
axes[0].set_ylabel('MSE'); axes[1].legend(fontsize=5.5, ncol=2)
save_fig(fig, 'fig03_learning_curves')
''')

# ------------------------------------------------------------------ 3. one step
md('## 3. One step accuracy on held out currents')
code(r'''
held = O[O.split.isin(TESTSETS)]
rows = []
for m in ALL:
    o = O[O.model == m]
    if not len(o):
        continue
    row = dict(model=name(m))
    for s in ('val',) + TESTSETS:
        x = o[o.split == s]
        if len(x):
            g = per_seed(x, 'rmse').iloc[0]
            row[SPLIT_NAME[s]] = pm(g['mean'], g['std'])
    rows.append(row)
save_table(pd.DataFrame(rows), 'table04_rmse_by_split', f'{HERE_NAME}: one step RMSE (mV) by split, mean ± SD over seeds')

rows = []
for m in ALL:
    x = held[held.model == m]
    if len(x):
        rows.append(dict(model=name(m), **{c: pm(*per_seed(x, k).iloc[0], d) for c, k, d in
                                           (('RMSE (mV)', 'rmse', 3), ('MAE (mV)', 'mae', 3), ('R2', 'r2', 4))}))
T05 = pd.DataFrame(rows)
save_table(T05, 'table05_one_step_heldout', f'{HERE_NAME}: one step accuracy on all held out currents ({held.groupby(["phenotype", "amp"]).ngroups} traces)')

means = held.groupby('model').rmse.mean()
BEST = min([m for m in MODELS if m in means], key=lambda m: means[m])
piv = held.groupby(['model', 'phenotype', 'amp']).rmse.mean().unstack(0)
cols = [m for m in ALL if m in piv]
rows = []
if len(cols) >= 3:
    fr = friedmanchisquare(*[piv[c] for c in cols])
    rows.append(dict(comparison=f'Friedman over {len(cols)} models', n=len(piv), stat=f'chi2 = {fr.statistic:.1f}', p=float(fr.pvalue)))
for o in cols:
    if o != BEST:
        p, r, n = paired(piv[BEST], piv[o])
        rows.append(dict(comparison=f'{name(BEST)} vs {name(o)}', n=n, median_diff=float(np.nanmedian(piv[BEST] - piv[o])), p=p, r_rb=r))
ST1 = pd.DataFrame(rows)
ST1['p_holm'] = holm(ST1['p'].fillna(1.0))
save_table(ST1.round(6), 'table06_one_step_stats',
           f'{HERE_NAME}: one step RMSE, lowest mean ({name(BEST)}) against every other model; Wilcoxon on per trace values averaged over seeds, Holm corrected')
''')

code(r'''
g = held.groupby(['phenotype', 'model']).rmse.mean().unstack('model')
g = g.reindex(PHEN)[[m for m in ALL if m in g]]
fig, ax = plt.subplots(figsize=(4.8, 0.28 * len(PHEN) + 1.0))
im = ax.imshow(np.log10(g.values), cmap='Blues_r', aspect='auto')
for i in range(g.shape[0]):
    for j in range(g.shape[1]):
        v = g.values[i, j]
        if np.isfinite(v):
            ax.text(j, i, f'{v:.2f}' if v < 10 else f'{v:.0f}', ha='center', va='center', fontsize=5.2,
                    color='white' if np.log10(v) < np.nanmean(np.log10(g.values)) else NAVY)
ax.set_xticks(range(g.shape[1])); ax.set_xticklabels([name(m) for m in g.columns], rotation=35, ha='right')
ax.set_yticks(range(g.shape[0])); ax.set_yticklabels(g.index)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title(f'{HERE_NAME}: one step RMSE (mV) on held out currents')
save_fig(fig, 'fig04_rmse_heatmap')

# held out example: engine, ARX and persistence one step, with a zoom on one spike
ex = sorted([t for t in DATA['test_interp']], key=lambda t: -len(t['spikes']))
ex = [t for t in ex if len(t['spikes']) >= 3][:1] or DATA['test_interp'][:1]
t = ex[0]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw=dict(width_ratios=[2.2, 1]))
tt = np.arange(len(t['V'])) * S.DT
for m, ls in ((ENGINE, '-'), ('ARX', '--'), ('Persistence', ':')):
    tag = f'{D}_{m}_s0' if m in MODELS else f'{D}_{m}'
    r = load_json(tag)
    if not r:
        continue
    vs, is_ = scalers(r)
    p = S.one_step(load_net(tag, m), t, vs, is_, device)
    for ax in axes:
        ax.plot(tt[S.L:], p, color=COL[m], lw=0.6, ls=ls, label=f'{name(m)} (RMSE {np.sqrt(np.mean((p - t["V"][S.L:]) ** 2)):.2f} mV)')
for ax in axes:
    ax.plot(tt, t['V'], color=NAVY, lw=0.5, alpha=0.6, label='recorded' if D != 'adex' else 'simulator')
sp = t['spikes'][len(t['spikes']) // 2] if len(t['spikes']) else tt[len(tt) // 2]
axes[1].set_xlim(sp - 3, sp + 6)
axes[0].set_title(f"{t['phenotype']}, held out current {t['amp']:g}: one step prediction"); axes[1].set_title('Zoom on one spike')
axes[0].set_xlabel('Time (ms)'); axes[1].set_xlabel('Time (ms)'); axes[0].set_ylabel('V (mV)')
axes[0].legend(fontsize=5.5, loc='lower right')
save_fig(fig, 'fig05_one_step_example')

fig, ax = plt.subplots(figsize=(4.4, 2.4))
for m in ALL:
    prof = [p for r in R.get(m, []) for v in r['ste'].values() for p in v]
    if prof:
        x = (np.arange(len(prof[0])) - 50) * S.DT
        ax.plot(x, np.mean(prof, 0), color=COL[m], lw=0.8, ls='--' if m in ('ARX', 'Persistence') else '-', label=name(m))
ax.set_yscale('log'); ax.set_xlabel('Time from spike peak (ms)'); ax.set_ylabel('Mean |error| (mV)')
ax.set_title(f'{HERE_NAME}: one step error around spikes (held out, inside)')
ax.legend(fontsize=5.5, ncol=2)
save_fig(fig, 'fig06_spike_triggered_error')
''')

md('## 4. Input noise at test time')
code(r'''
if len(NZ):
    rows = []
    for m in ALL:
        x = NZ[NZ.model == m]
        if len(x):
            row = dict(model=name(m))
            for sig in sorted(x.sigma.unique()):
                row[f'{sig:g} mV'] = pm(*per_seed(x[x.sigma == sig], 'rmse').iloc[0])
            rows.append(row)
    save_table(pd.DataFrame(rows), 'table07_noise_test_time', f'{HERE_NAME}: RMSE (mV) against clean V when clean trained models see noisy input (held out, inside)')
    fig, ax = plt.subplots(figsize=(4.0, 2.5))
    for m in ALL:
        x = NZ[NZ.model == m]
        if len(x):
            g = x.groupby(['sigma', 'seed']).rmse.mean().groupby('sigma').agg(['mean', 'std'])
            ax.errorbar(g.index, g['mean'], yerr=g['std'].fillna(0), color=COL[m], marker=MARK[m], ms=2.5, lw=0.8,
                        ls='--' if m in ('ARX', 'Persistence') else '-', label=name(m))
    s = np.array(sorted(NZ.sigma.unique()))
    ax.plot(s, s, color=GREY, lw=0.5, ls=':', label='input noise level')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Input noise SD (mV)'); ax.set_ylabel('RMSE (mV)')
    ax.set_title(f'{HERE_NAME}: robustness to input noise'); ax.legend(fontsize=5.3, ncol=2)
    save_fig(fig, 'fig07_noise_test_time')
''')

# ------------------------------------------------------------------ 5. gate and fine tuning jobs
md('## 5. Trust gate and noisy input fine tuning (one launch)')
code(r'''
GKW = dict(KW, cfg=CFG_GATE)
gjobs = []
for s in GATE_SEEDS:
    first = s == GATE_SEEDS[0]
    gjobs += [job('gate', f'gate_{D}_{m}_s{s}', detector=m, run=f'{D}_{m}_s{s}', seed=s, save=first, **GKW)
              for m in MODELS if os.path.exists(f'{RUNS}/{D}_{m}_s{s}.pt')]
    if os.path.exists(f'{RUNS}/{D}_{ENGINE}_s{s}.pt'):
        gjobs.append(job('gate', f'gate_{D}_{ENGINE}ahead_s{s}', detector=ENGINE, horizon=HORIZON, run=f'{D}_{ENGINE}_s{s}',
                         seed=s, save=first, **GKW))
gjobs += [job('gate', f'gate_{D}_{d}', detector=d, seed=0, save=True, **GKW) for d in DNAME]
fjobs = [job('finetune', f'ft_{D}_{m}_s{s}', model=m, seed=s, base=f'{D}_{m}_s{s}', cfg=CFG_FT, **KW)
         for m in MODELS for s in FT_SEEDS if os.path.exists(f'{RUNS}/{D}_{m}_s{s}.pt')]
both = sorted(fjobs, key=lambda j: order[j['model']]) + sorted(gjobs, key=lambda j: -j.get('horizon', 1))
print(len(gjobs), 'gate jobs and', len(fjobs), 'fine tuning jobs')
S.launch(both, RUNS, SCRIPT, n_gpus, PER_GPU)

def dname(j):
    d = j['detector']
    if d in S.MODELS:
        return name(d) + (f', {j["horizon"] * S.DT:g} ms ahead' if j.get('horizon', 1) > 1 else '')
    return DNAME[d]

def load_gate(folder=RUNS, prefix=f'gate_{D}_'):
    out = {}
    for f in sorted(glob.glob(f'{folder}/{prefix}*.json')):
        r = json.load(open(f))
        out.setdefault(dname(r['job']), []).append(r)
    return {d: out[d] for d in DET_ORDER if d in out}

def gframe(Gd, key):
    return pd.DataFrame([dict(detector=d, seed=r['job'].get('seed', 0), **x) for d, runs in Gd.items() for r in runs for x in r[key]])

GT = load_gate()
print('detectors', {d: len(v) for d, v in GT.items()})
''')

code(r'''
def det_table(df, col, d=3):
    kinds = [k for k in G.KINDS + ['any'] if k in set(df.kind)]
    g = df.groupby(['detector', 'kind', 'seed'])[col].mean().groupby(['detector', 'kind']).agg(['mean', 'std'])
    t = g.apply(lambda r: pm(r['mean'], r['std'], d), axis=1).unstack('kind')
    t = t.reindex([x for x in DET_ORDER if x in t.index])[[k for k in kinds if k in t.columns]]
    t.columns = [KIND_NAME[k] for k in t.columns]
    return t.reset_index()

EA, SA, VD = gframe(GT, 'event_auc'), gframe(GT, 'auc'), gframe(GT, 'validity')
if len(EA):
    save_table(det_table(EA, 'event_auroc'), 'table08_gate_event_auroc',
               f'{HERE_NAME}: event AUROC, each artifact against the same stretch without it (mean ± SD over seeds)')
    save_table(det_table(SA, 'auroc'), 'table09_gate_sample_auroc', f'{HERE_NAME}: sample AUROC, artifact samples against clean samples')
    rows = []
    for d in [x for x in DET_ORDER if x in GT]:
        v = VD[VD.detector == d]
        row = dict(detector=d, **{f'alpha {a:g}': f'{v[v.alpha == a].exceed.mean():.4f}' for a in G.ALPHAS})
        x = v[v.alpha == 0.01]
        row['inside at 0.01'] = f'{x.exceed_test_interp.mean():.4f}'
        row['outside at 0.01'] = f'{x.exceed_test_extrap.mean():.4f}'
        rows.append(row)
    save_table(pd.DataFrame(rows), 'table10_gate_validity', f'{HERE_NAME}: share of clean held out samples above the conformal threshold; a valid gate stays near alpha')
    E = gframe(GT, 'events')
    rows = []
    for d in [x for x in DET_ORDER if x in GT]:
        e = E[(E.detector == d) & (E.alpha == 0.01)]
        if len(e):
            rows.append(dict(detector=d, **{f'recall, {KIND_NAME[k].lower()}': mean_sd(e[e.kind == k].groupby('seed').recall.mean(), 2) for k in G.KINDS},
                             **{'median delay (ms)': mean_sd(e.groupby('seed').delay_median.mean(), 2),
                                'false alarms per s': mean_sd(VD[(VD.detector == d) & (VD.alpha == 0.01)].alarms_per_s, 2)}))
    save_table(pd.DataFrame(rows), 'table11_gate_events', f'{HERE_NAME}: whole artifacts caught at alpha 0.01, delay to first flag, false alarms on clean traces')

    g = EA.groupby(['detector', 'kind']).event_auroc.mean().unstack('kind')
    g = g.reindex([d for d in DET_ORDER if d in g.index])[[k for k in G.KINDS + ['any'] if k in g.columns]]
    fig, ax = plt.subplots(figsize=(4.6, 0.3 * len(g) + 1.2))
    im = ax.imshow(g.values, cmap='Blues', vmin=0.4, vmax=1.0, aspect='auto')
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            v = g.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=5.4, color='white' if v > 0.8 else NAVY)
    ax.set_xticks(range(g.shape[1])); ax.set_xticklabels([KIND_NAME[k] for k in g.columns], rotation=35, ha='right')
    ax.set_yticks(range(g.shape[0])); ax.set_yticklabels(g.index)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.7, label='AUROC'); ax.set_title(f'{HERE_NAME}: event AUROC of each detector')
    save_fig(fig, 'fig08_gate_auroc_heatmap')

    key = [d for d in (ENG, ENG_AHEAD, 'ARX residual', 'Persistence residual', 'Rolling z score', 'Isolation forest') if d in GT]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for d in key:
        x = VD[VD.detector == d].groupby('alpha').exceed.mean()
        axes[0].plot(x.index, x.values, color=DCOL[d], ls=DLS.get(d, '-'), marker='o', ms=2.5, lw=0.9, label=d)
    a = np.array(G.ALPHAS)
    axes[0].plot(a, a, color=GREY, lw=0.6, ls=':'); axes[0].fill_between(a, a, 2 * a, color=LIGHT, lw=0)
    axes[0].set_xscale('log'); axes[0].set_yscale('log'); axes[0].set_xlabel('Target alpha'); axes[0].set_ylabel('Share of clean samples flagged')
    axes[0].set_title('Conformal validity')
    DO = gframe(GT, 'dose')
    if len(DO):
        for d in key:
            x = DO[(DO.detector == d) & (DO.kind == 'any')].groupby('scale').event_auroc.mean()
            axes[1].plot(x.index, x.values, color=DCOL[d], ls=DLS.get(d, '-'), marker='o', ms=2.5, lw=0.9, label=d)
    axes[1].set_xlabel('Artifact size (1 = standard)'); axes[1].set_ylabel('Event AUROC, any artifact'); axes[1].set_title('Dose response')
    axes[1].legend(fontsize=5.5, loc='lower right')
    save_fig(fig, 'fig09_gate_validity_dose')
''')

# ------------------------------------------------------------------ 6. faithfulness
md('## 6. Faithfulness: fine tuning, closed loop and the horizon benchmark')
code(r'''
FT = [r for r in (load_json(f'ft_{D}_{m}_s{s}') for m in MODELS for s in FT_SEEDS) if r]
rows = []
for m in MODELS:
    rs = [r for r in FT if r['job']['model'] == m]
    if rs:
        sig = pd.Series([r['best_sigma'] for r in rs]).value_counts().to_dict()
        rows.append(dict(model=name(m), runs=len(rs), **{'noise kept (mV: runs)': '; '.join(f'{k:g}: {v}' for k, v in sorted(sig.items())),
                         'epoch kept': mean_sd([r['best_epoch'] for r in rs], 1), 'validation score, saved': mean_sd([r['base_score'] for r in rs]),
                         'validation score, tuned': mean_sd([r['best_score'] for r in rs])}))
save_table(pd.DataFrame(rows), 'table12_finetune_choice',
           f'{HERE_NAME}: noisy input fine tuning, noise level and epoch kept on validation (score = closed loop rate error + van Rossum per spike; noise 0 = saved weights kept)')

hist = pd.DataFrame([dict(model=r['job']['model'], seed=r['job']['seed'], **h) for r in FT for h in r['history']])
if len(hist):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    g = hist[hist.model == (ENGINE if ENGINE in MODELS else MODELS[0])]
    for ax, col, yl in zip(axes, ('rate_err', 'val_rmse'), ('Closed loop rate error (validation)', 'One step RMSE, validation (mV)')):
        base = g[g.sigma == 0].groupby('seed')[col].first()
        for k, (sig, gg) in enumerate(g[g.sigma > 0].groupby('sigma')):
            c = [BLUE, ORANGE, RUST, PURPLE][k % 4]
            curve = pd.concat([base.rename(0)] + [ge.set_index('seed')[col].rename(ep) for ep, ge in gg.groupby('epoch')], axis=1)
            ax.plot(curve.columns, curve.mean(0), color=c, marker='o', ms=2.5, lw=0.9, label=f'{sig:g} mV')
            ax.fill_between(curve.columns, curve.min(0), curve.max(0), color=c, alpha=0.15, lw=0)
        ax.set_xlabel('Epoch (0 = saved weights)'); ax.set_ylabel(yl)
    axes[0].legend(title='input noise', fontsize=5.5, title_fontsize=6)
    axes[0].set_title(f'{HERE_NAME}, {ENG}: fine tuning against validation')
    save_fig(fig, 'fig10_finetune_curves')
''')

code(r'''
HKW = dict(KW, cfg=CFG_HZ)
hjobs = []
for m in MODELS:
    for s in FT_SEEDS:
        for v, run in (('base', f'{D}_{m}_s{s}'), ('ft', f'ft_{D}_{m}_s{s}')):
            if os.path.exists(f'{RUNS}/{run}.pt'):
                hjobs.append(job('horizon', f'hz_{D}_{v}_{m}_s{s}', model=m, seed=s, variant=v, run=run, **HKW))
hjobs += [job('horizon', f'hz_{D}_base_{m}', model=m, seed=0, variant='base', **HKW) for m in ('ARX', 'Persistence')]
hjobs.sort(key=lambda j: order[j['model']])
print(len(hjobs), 'horizon jobs')
S.launch(hjobs, RUNS, SCRIPT, n_gpus, PER_GPU)

def load_hz(folder=RUNS, d=D):
    H, C = [], []
    for f in sorted(glob.glob(f'{folder}/hz_{d}_*.json')):
        r = json.load(open(f)); j = r['job']
        k = dict(model=j['model'], variant=j['variant'], seed=j['seed'])
        H += [dict(k, **x) for x in r['horizon']]
        C += [dict(k, **x) for x in r['closed_loop']]
    H, C = pd.DataFrame(H), pd.DataFrame(C)
    for df in (H, C):
        if len(df):
            df['label'] = [lab(m, v) for m, v in zip(df.model, df.variant)]
    return H, C

HZ, CZ = load_hz()
print('horizon rows', len(HZ), '| closed loop rows', len(CZ))
''')

code(r'''
CLM = [('gamma', 'Gamma', 3, 'higher'), ('rate_err', 'rate error', 2, 'lower'), ('isi_w1', 'ISI distance (ms)', 2, 'lower'),
       ('vp_norm', 'Victor Purpura per spike', 2, 'lower'), ('vr', 'van Rossum', 2, 'lower'), ('rmse', 'RMSE (mV)', 2, 'lower')]
HZ_MODELS = [(m, v) for m in MODELS for v in ('base', 'ft')] + [('ARX', 'base'), ('Persistence', 'base')]
m0 = ENGINE if ENGINE in MODELS else MODELS[0]

if len(CZ):
    rows = []
    for m, v in HZ_MODELS:
        d = CZ[(CZ.model == m) & (CZ.variant == v)]
        if len(d):
            rows.append(dict(model=lab(m, v), **{nm: pm(*per_seed(d, col).iloc[0], dd) for col, nm, dd, _ in CLM}))
    save_table(pd.DataFrame(rows), 'table13_closed_loop_before_after',
               f'{HERE_NAME}: closed loop on held out currents after the warm up, saved and fine tuned (mean ± SD over seeds)')
    rows = []
    for m in MODELS:
        for col, nm, _, better in CLM[:5]:
            pv = CZ[CZ.model == m].groupby(['variant', 'phenotype', 'amp'])[col].mean().unstack(0)
            if 'base' in pv and 'ft' in pv:
                p, r, n = paired(pv['ft'], pv['base'])
                rows.append(dict(model=name(m), metric=nm, n=n, saved=float(pv['base'].mean()), tuned=float(pv['ft'].mean()), p=p, r_rb=r, better=better))
    st = pd.DataFrame(rows)
    if len(st):
        st['p_holm'] = holm(st['p'].fillna(1.0))
    save_table(st.round(4), 'table14_closed_loop_stats',
               f'{HERE_NAME}: fine tuned against saved weights in closed loop; Wilcoxon on per trace values averaged over seeds, Holm corrected over all rows')

    # closed loop examples, saved against tuned
    tests = [t for s in TESTSETS if DATA.get(s) for t in DATA[s]]
    pick, seen = [], set()
    for t in sorted(tests, key=lambda t: (t['split'] != 'test_interp', -len(t['spikes']))):
        if t['phenotype'] not in seen and len(t['spikes']) >= 2:
            pick.append(t); seen.add(t['phenotype'])
    pick = pick[:4]
    W = S.warm_steps(pick) if pick else 0
    fig, axes = plt.subplots(len(pick), 2, figsize=(7.0, 1.05 * len(pick) + 0.5), sharex=True, squeeze=False)
    for k, v in enumerate(('base', 'ft')):
        tag = f'{D}_{m0}_s0' if v == 'base' else f'ft_{D}_{m0}_s0'
        if not pick or not os.path.exists(f'{RUNS}/{tag}.pt'):
            continue
        r = load_json(tag)
        roll = S.rollout(load_net(tag, m0), pick, *scalers(r), device)
        for i, t in enumerate(pick):
            ax = axes[i, k]
            tt = np.arange(len(t['V'])) * S.DT + t0_ms
            ax.axvspan(tt[0], tt[W], color=shade(GREY, 0.75), lw=0)
            ax.plot(tt, t['V'], color=NAVY, lw=0.45)
            ax.plot(tt, roll[i], color=COL[m0] if v == 'ft' else shade(COL[m0], 0.45), lw=0.45)
            if k == 0:
                ax.set_ylabel(f"{t['phenotype']}\n{t['amp']:g}", rotation=0, ha='right', va='center', fontsize=6)
            if i == 0:
                ax.set_title(f"{ENG}, {'tuned' if v == 'ft' else 'saved'}: closed loop on held out currents")
    for ax in axes[-1]:
        ax.set_xlabel('Time (ms)')
    fig.legend([Patch(color=shade(GREY, 0.75)), plt.Line2D([], [], color=NAVY), plt.Line2D([], [], color=ORANGE)],
               ['warm up (true V)', 'data', 'closed loop'], ncol=3, loc='lower center', bbox_to_anchor=(0.5, -0.03), fontsize=6)
    save_fig(fig, 'fig11_closed_loop_before_after')

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    for ax, (col, nm) in zip(axes, (('rate_err', 'Closed loop rate error'), ('vp_norm', 'Victor Purpura per spike'), ('isi_w1', 'ISI distance (ms)'))):
        for i, m in enumerate(MODELS):
            g = CZ[CZ.model == m].groupby(['variant', 'seed'])[col].mean().unstack(0)
            if 'base' in g and 'ft' in g:
                for s, r in g.iterrows():
                    ax.plot([i - 0.15, i + 0.15], [r['base'], r['ft']], color=COL[m], lw=0.6, marker='o', ms=2)
        for m, ls in (('ARX', '--'), ('Persistence', ':')):
            x = CZ[CZ.model == m][col].mean()
            if np.isfinite(x):
                ax.axhline(x, color=GREY, ls=ls, lw=0.7, label=name(m))
        ax.set_xticks(range(len(MODELS))); ax.set_xticklabels([name(m) for m in MODELS], rotation=40, ha='right')
        ax.set_title(nm); ax.set_yscale('symlog', linthresh=0.1)
    axes[0].set_ylabel('saved (left) to tuned (right), one line per seed'); axes[-1].legend(fontsize=5.5)
    save_fig(fig, 'fig12_paired_before_after')
''')

code(r'''
def hz_table(H, col, hs, d=2):
    rows = []
    for m, v in HZ_MODELS:
        x = H[(H.model == m) & (H.variant == v)]
        if len(x):
            row = dict(model=lab(m, v))
            for h in hs:
                xx = x[x.h == h]
                if len(xx) and xx[col].notna().any():
                    row[f'{ms(h):g} ms'] = pm(*per_seed(xx, col).iloc[0], d)
            rows.append(row)
    return pd.DataFrame(rows)

def hz_stats(H, col, hs, ref):
    rows = []
    for h in hs:
        piv = H[H.h == h].groupby(['label', 'phenotype', 'amp'])[col].mean().unstack(0)
        if ref not in piv:
            continue
        cols = [c for c in piv if piv[c].notna().all()]
        if len(cols) >= 3:
            fr = friedmanchisquare(*[piv[c] for c in cols])
            rows.append(dict(horizon_ms=ms(h), comparison=f'Friedman over {len(cols)} models', n=len(piv), p=float(fr.pvalue), stat=f'chi2 = {fr.statistic:.1f}'))
        for o in piv:
            if o != ref:
                p, r, n = paired(piv[ref], piv[o])
                rows.append(dict(horizon_ms=ms(h), comparison=f'{ref} vs {o}', n=n, median_diff=float(np.nanmedian(piv[ref] - piv[o])), p=p, r_rb=r))
    return pd.DataFrame(rows)

def hz_plot(H, col, hs, ax, logy=False, models=None):
    for m, v in (models or HZ_MODELS):
        x = H[(H.model == m) & (H.variant == v) & H.h.isin(hs)]
        if not len(x) or x[col].isna().all():
            continue
        g = x.groupby(['h', 'seed'])[col].mean().groupby('h').agg(['mean', 'std'])
        ls = ':' if m == 'Persistence' else '--' if m == 'ARX' or v == 'base' else '-'
        c = COL[m] if v == 'ft' or m in ('ARX', 'Persistence') else shade(COL[m], 0.45)
        ax.errorbar(ms(g.index.values), g['mean'], yerr=g['std'].fillna(0), color=c, ls=ls, marker=MARK[m], ms=2.5, lw=0.9, capsize=0, label=lab(m, v))
    ax.set_xscale('log'); ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%g'))
    if logy:
        ax.set_yscale('log')
    ax.set_xlabel('Horizon (ms)')

ALLH = F.HORIZONS + F.LONG
if len(HZ):
    save_table(hz_table(HZ, 'rmse', ALLH), 'table15_horizon_rmse',
               f'{HERE_NAME}: RMSE (mV) of the h ahead prediction on held out currents; every model runs on its own output for h samples, current known')
    save_table(hz_table(HZ, 'gamma_1ms', F.HORIZONS, 3), 'table16_horizon_gamma',
               f'{HERE_NAME}: spike coincidence Gamma (1 ms window) of the h ahead trace on held out currents; 1 perfect, 0 chance')
    REF = lab(m0, 'ft') if (HZ.variant == 'ft').any() else lab(m0, 'base')
    st = pd.concat([hz_stats(HZ, 'gamma_1ms', [10, 30, 50], REF).assign(metric='Gamma, 1 ms'),
                    hz_stats(HZ, 'rmse', [1, 10, 30], REF).assign(metric='RMSE')], ignore_index=True)
    if len(st):
        st['p_holm'] = holm(st['p'].fillna(1.0))
    save_table(st.round(5), 'table17_horizon_stats', f'{HERE_NAME}: {REF} against every other model; Wilcoxon on per trace values averaged over seeds, Holm corrected over all rows')

    key = [k for k in [(m0, 'base'), (m0, 'ft'), ('LSTM', 'ft'), ('TCN', 'base'), ('MLP', 'base'), ('ARX', 'base'), ('Persistence', 'base')]
           if k[0] in MODELS + ['ARX', 'Persistence']]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    hz_plot(HZ, 'rmse', ALLH, axes[0], True, key); axes[0].set_ylabel('RMSE (mV)'); axes[0].set_title(f'{HERE_NAME}: error against horizon')
    hz_plot(HZ, 'gamma_1ms', F.HORIZONS, axes[1], False, key); axes[1].set_ylabel('Gamma, 1 ms window'); axes[1].set_title('Spike timing against horizon')
    axes[1].axhline(0, color=GREY, lw=0.5); axes[1].legend(fontsize=5.5, loc='upper left', bbox_to_anchor=(1.01, 1))
    save_fig(fig, 'fig13_horizon_curves')

    rows = []
    for m, v in HZ_MODELS:
        x = HZ[(HZ.model == m) & (HZ.variant == v) & HZ.h.isin(F.HORIZONS)]
        for s, xs in x.groupby('seed'):
            g = xs.groupby('h').gamma_1ms.mean()
            reach = 0.0
            for h in sorted(g.index):
                if g[h] >= 0.5:
                    reach = ms(h)
                else:
                    break
            rows.append(dict(label=lab(m, v), model=m, seed=s, reach=reach))
    RE = pd.DataFrame(rows)
    if len(RE):
        order_r = RE.groupby('label').reach.mean().sort_values().index
        fig, ax = plt.subplots(figsize=(4.4, 0.2 * len(order_r) + 1.0))
        for i, l in enumerate(order_r):
            x = RE[RE.label == l]
            m = x.model.iloc[0]
            ax.barh(i, x.reach.mean(), color=COL[m] if 'tuned' in l or m in ('ARX', 'Persistence') else shade(COL[m], 0.45))
            ax.scatter(x.reach, np.full(len(x), i), s=6, color=NAVY, zorder=3)
        ax.set_yticks(range(len(order_r))); ax.set_yticklabels(order_r)
        ax.set_xlabel('Furthest horizon with Gamma (1 ms) >= 0.5 (ms)'); ax.set_title(f'{HERE_NAME}: spike forecast reach')
        save_fig(fig, 'fig14_spike_forecast_reach')
        save_table(RE.groupby('label').reach.agg(['mean', 'std']).round(2).reset_index().rename(columns={'label': 'model', 'mean': 'reach (ms)', 'std': 'SD'}),
                   'table18_spike_forecast_reach', f'{HERE_NAME}: furthest horizon at which the h ahead trace keeps Gamma (1 ms) >= 0.5, per seed')
''')

code(r'''
# one held out trace predicted 3 ms ahead by each model
H3 = 30
t = ex[0]
cands = [(m0, 'ft', f'ft_{D}_{m0}_s0'), (m0, 'base', f'{D}_{m0}_s0'), ('ARX', 'base', f'{D}_ARX'), ('Persistence', 'base', f'{D}_Persistence')]
cands = [c for c in cands if os.path.exists(f'{RUNS}/{c[2]}.json')]
fig, axes = plt.subplots(len(cands), 1, figsize=(7.0, 1.1 * len(cands) + 0.4), sharex=True, sharey=True, squeeze=False)
tt = np.arange(len(t['V'])) * S.DT + t0_ms
for ax, (m, v, tag) in zip(axes[:, 0], cands):
    r = load_json(tag)
    vs, is_ = scalers(r)
    idx, p = F.ahead(load_net(tag, m), t['V'], t['I'], vs, is_, device, H3, [H3])[H3]
    ax.plot(tt, t['V'], color=NAVY, lw=0.5)
    ax.plot(tt[idx], p, color=COL[m] if v == 'ft' or m in ('ARX', 'Persistence') else shade(COL[m], 0.45), lw=0.5, ls='--')
    ax.set_title(f'{lab(m, v)}, {ms(H3):g} ms ahead', fontsize=6.5); ax.set_ylabel('V (mV)')
axes[-1, 0].set_xlabel('Time (ms)')
save_fig(fig, 'fig15_three_ms_ahead_example')
''')

# ------------------------------------------------------------------ 7. verification
md('## 7. Verification protocol')
code(r'''
def protocol(O, Gd, label):
    rows = []
    hd = O[O.split.isin(TESTSETS)]
    arx = hd[hd.model == 'ARX'].rmse.mean()
    Ev = gframe(Gd, 'event_auc') if Gd else pd.DataFrame(columns=['detector', 'kind', 'event_auroc'])
    Vd = gframe(Gd, 'validity') if Gd else pd.DataFrame(columns=['detector', 'alpha', 'exceed_test_interp'])
    anyk = Ev[Ev.kind == 'any']
    classic = anyk[anyk.detector.isin(list(DNAME.values()))].groupby('detector').event_auroc.mean()
    best_classic = classic.max() if len(classic) else np.nan
    for m in MODELS:
        o = hd[hd.model == m]
        if not len(o):
            continue
        r_in = O[(O.model == m) & (O.split == 'test_interp')].rmse.mean()
        r_out = O[(O.model == m) & O.split.isin(('test_extrap', 'test_far'))].rmse.mean()
        au = anyk[anyk.detector == name(m)].event_auroc.mean()
        fa = Vd[(Vd.detector == name(m)) & (Vd.alpha == 0.01)].exceed_test_interp.mean() / 0.01
        checks = {f"one step RMSE / ARX <= {VERIFY['arx_ratio']:g}": (o.rmse.mean() / arx, o.rmse.mean() / arx <= VERIFY['arx_ratio']),
                  f"outside / inside RMSE <= {VERIFY['out_in_ratio']:g}": (r_out / r_in, r_out / r_in <= VERIFY['out_in_ratio']),
                  f"gate AUROC - best classic >= {VERIFY['gate_margin']:g}": (au - best_classic, au - best_classic >= VERIFY['gate_margin']),
                  f"false alarms inside / alpha <= {VERIFY['alarm_ratio']:g}": (fa, fa <= VERIFY['alarm_ratio'])}
        row = dict(data=label, model=name(m))
        for k, (v, ok) in checks.items():
            row[k] = 'n/a' if not np.isfinite(v) else f"{v:.3g} {'PASS' if ok else 'FAIL'}"
        row['passed'] = f"{sum(np.isfinite(v) and bool(ok) for v, ok in checks.values())} of {len(checks)}"
        c = CL[(CL.model == m) & CL.split.isin(TESTSETS)].gamma.mean() if len(CL) else np.nan
        row['closed loop Gamma (reported only)'] = 'n/a' if not np.isfinite(c) else f'{c:.3g} INFO'
        rows.append(row)
    return rows

PROT = pd.DataFrame(protocol(O, GT, HERE_NAME))
save_table(PROT, 'table19_verification', f'{HERE_NAME}: offline verification protocol (the deployment throughput check of notebook 2 does not depend on the data and is not repeated); means over seeds and held out traces')
if len(PROT):
    checks = [c for c in PROT.columns if c not in ('data', 'model', 'passed')]
    fig, ax = plt.subplots(figsize=(6.0, 0.32 * len(PROT) + 1.1))
    for i, r in PROT.iterrows():
        for j, c in enumerate(checks):
            v = r[c]
            col = LIGHT if v == 'n/a' or v.endswith('INFO') else shade(GREEN, 0.5) if v.endswith('PASS') else shade(RUST, 0.55)
            ax.add_patch(Rectangle((j, i), 0.96, 0.9, fc=col, ec='none'))
            ax.text(j + 0.48, i + 0.45, v.split()[0], ha='center', va='center', fontsize=5.4)
    ax.set_xlim(0, len(checks)); ax.set_ylim(len(PROT), 0)
    ax.set_xticks(np.arange(len(checks)) + 0.48); ax.set_xticklabels(checks, rotation=25, ha='right')
    ax.set_yticks(np.arange(len(PROT)) + 0.45); ax.set_yticklabels(PROT.model)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(f'{HERE_NAME}: verification (green pass, rust fail, grey reported only)')
    save_fig(fig, 'fig16_verification')
''')

# ------------------------------------------------------------------ 8. across data sets
md('''## 8. Across data sets

Every attached result is read through the same definitions: held out one step RMSE (means over seeds), event AUROC of the
trust gate for any artifact, Gamma (1 ms window) of the 3 ms ahead trace, and closed loop rate error before and after
fine tuning. Data sets whose notebooks are not attached are left out.''')
code(r'''
def collect():
    """Reads this notebook's runs and the attached ones into one long table of key numbers per data set."""
    folders = [RUNS] + sorted(glob.glob(f'{OTHER}/*'))
    CAUSAL_ALLEN = D == 'allen' or bool(glob.glob(f'{OTHER}/gen_allen/*.json'))
    one, gate_rows, hz_rows, cl_rows, seen = [], [], [], [], set()
    for folder in folders:
        for f in sorted(glob.glob(f'{folder}/*.json')):
            b = os.path.basename(f)
            if b in seen or b.startswith('jobs_'):
                continue
            seen.add(b)
            try:
                r = json.load(open(f))
                j = r['job']
            except Exception:
                continue
            task = j.get('task')
            data = {'synth': 'synth', 'baseline': 'synth', 'allen': 'allen'}.get(task, j.get('data', 'synth'))
            ds = DNAME_DATA.get(data, data)
            if folder != RUNS and ds == HERE_NAME:
                continue  # this notebook's own data set: only its own runs count
            if ds == 'Allen' and CAUSAL_ALLEN and os.path.basename(folder) in ('nb2', 'nb3'):
                continue  # the causal Allen rerun replaces the filtered Allen runs of notebooks 2 and 3
            if task in ('synth', 'baseline', 'allen', 'train') and 'one_step' in r:
                for x in r['one_step']:
                    if x['split'] in TESTSETS:
                        one.append(dict(data=ds, model=j['model'], seed=j.get('seed', 0), rmse=x['rmse']))
            elif task == 'gate':
                d = j['detector']
                det = ('engine ahead' if j.get('horizon', 1) > 1 else d) if d in S.MODELS else 'classic'
                for x in r['event_auc']:
                    if x['kind'] == 'any':
                        gate_rows.append(dict(data=ds, detector=det, name=d, seed=j.get('seed', 0), auroc=x['event_auroc']))
            elif task == 'horizon':
                for x in r['horizon']:
                    if x['h'] == 30 and 'gamma_1ms' in x:
                        hz_rows.append(dict(data=ds, model=j['model'], variant=j['variant'], seed=j['seed'], gamma=x['gamma_1ms'], rmse=x['rmse']))
                for x in r['closed_loop']:
                    cl_rows.append(dict(data=ds, model=j['model'], variant=j['variant'], seed=j['seed'], rate_err=x['rate_err'], vp=x['vp_norm']))
    return pd.DataFrame(one), pd.DataFrame(gate_rows), pd.DataFrame(hz_rows), pd.DataFrame(cl_rows)

A1, AG, AH, AC = collect()
ORDER = [d for d in ('Izhikevich', 'AdEx', 'Allen', 'Motor cortex') if d in set(A1.get('data', pd.Series(dtype=str)))]
print('data sets found:', ORDER)

def seed_mean(df, col, **sel):
    x = df
    for k, v in sel.items():
        x = x[x[k] == v]
    if not len(x):
        return np.nan, np.nan
    s = x.groupby('seed')[col].mean()
    return float(s.mean()), float(s.std(ddof=1)) if len(s) > 1 else np.nan

rows = []
for ds in ORDER:
    eng = seed_mean(A1, 'rmse', data=ds, model=ENGINE)
    arx = seed_mean(A1, 'rmse', data=ds, model='ARX')
    per = seed_mean(A1, 'rmse', data=ds, model='Persistence')
    learned = {m: seed_mean(A1, 'rmse', data=ds, model=m)[0] for m in S.MODELS}
    best = min((m for m in learned if np.isfinite(learned[m])), key=lambda m: learned[m], default=None)
    g_eng = seed_mean(AG, 'auroc', data=ds, name=ENGINE, detector=ENGINE) if len(AG) else (np.nan, np.nan)
    g_cls = AG[(AG.data == ds) & (AG.detector == 'classic')].groupby('name').auroc.mean() if len(AG) else pd.Series(dtype=float)
    hz = AH[AH.data == ds] if len(AH) else AH
    gt = seed_mean(hz, 'gamma', model=ENGINE, variant='ft') if len(hz) else (np.nan, np.nan)
    gb = max([seed_mean(hz, 'gamma', model=m)[0] for m in ('ARX', 'Persistence')] or [np.nan]) if len(hz) else np.nan
    cl = AC[AC.data == ds] if len(AC) else AC
    rb = seed_mean(cl, 'rate_err', model=ENGINE, variant='base') if len(cl) else (np.nan, np.nan)
    rt = seed_mean(cl, 'rate_err', model=ENGINE, variant='ft') if len(cl) else (np.nan, np.nan)
    rows.append({'data': ds, f'{ENG} one step RMSE (mV)': pm(*eng, 3), 'ARX (mV)': pm(*arx, 3), 'persistence (mV)': pm(*per, 3),
                 f'{ENG} / ARX': f'{eng[0] / arx[0]:.3f}' if np.isfinite(eng[0] / arx[0]) else '',
                 'best learned model': name(best) if best else '',
                 f'gate AUROC, {ENG}': pm(*g_eng, 3), 'gate AUROC, best classic': f'{g_cls.max():.3f} ({g_cls.idxmax()})' if len(g_cls) else '',
                 f'Gamma 3 ms ahead, {ENG} tuned': pm(*gt, 3), 'Gamma 3 ms ahead, best baseline': f'{gb:.3f}' if np.isfinite(gb) else '',
                 f'closed loop rate error, {ENG} saved to tuned': f'{rb[0]:.2f} to {rt[0]:.2f}' if np.isfinite(rb[0]) and np.isfinite(rt[0]) else ''})
SUM = pd.DataFrame(rows)
save_table(SUM, 'table20_across_datasets', 'The same checks on every attached data set (mean ± SD over seeds; held out currents only)')
''')

code(r'''
if len(ORDER):
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.4))
    x = np.arange(len(ORDER))
    # one step RMSE relative to ARX
    for k, (m, c) in enumerate(((ENGINE, ORANGE), ('Persistence', '#BFC9CA'))):
        vals = [seed_mean(A1, 'rmse', data=d, model=m)[0] / seed_mean(A1, 'rmse', data=d, model='ARX')[0] for d in ORDER]
        axes[0].bar(x + (k - 0.5) * 0.38, vals, 0.36, color=c, label=name(m))
    axes[0].axhline(1, color=GREY, lw=0.6, ls='--'); axes[0].set_yscale('log')
    axes[0].set_title('One step RMSE / ARX'); axes[0].legend(fontsize=5.5)
    if len(AG):
        for k, (sel, c, nm) in enumerate(((dict(name=ENGINE, detector=ENGINE), ORANGE, ENG), (None, GREY, 'best classic'))):
            vals = []
            for d in ORDER:
                if sel:
                    vals.append(seed_mean(AG, 'auroc', data=d, **sel)[0])
                else:
                    g = AG[(AG.data == d) & (AG.detector == 'classic')].groupby('name').auroc.mean()
                    vals.append(g.max() if len(g) else np.nan)
            axes[1].bar(x + (k - 0.5) * 0.38, vals, 0.36, color=c, label=nm)
        axes[1].set_ylim(0.4, 1.0); axes[1].legend(fontsize=5.5)
    axes[1].set_title('Gate event AUROC')
    if len(AH):
        for k, (m, v, c) in enumerate(((ENGINE, 'ft', ORANGE), (ENGINE, 'base', shade(ORANGE, 0.45)), ('ARX', 'base', GREY), ('Persistence', 'base', '#BFC9CA'))):
            vals = [seed_mean(AH[AH.data == d], 'gamma', model=m, variant=v)[0] if (AH.data == d).any() else np.nan for d in ORDER]
            axes[2].bar(x + (k - 1.5) * 0.2, vals, 0.19, color=c, label=lab(m, v))
        axes[2].legend(fontsize=5.0)
    axes[2].set_title('Gamma, 3 ms ahead')
    if len(AC):
        for k, (v, c) in enumerate((('base', shade(ORANGE, 0.45)), ('ft', ORANGE))):
            vals = [seed_mean(AC[AC.data == d], 'rate_err', model=ENGINE, variant=v)[0] if (AC.data == d).any() else np.nan for d in ORDER]
            axes[3].bar(x + (k - 0.5) * 0.38, vals, 0.36, color=c, label='saved' if v == 'base' else 'tuned')
        axes[3].set_yscale('log'); axes[3].legend(fontsize=5.5)
    axes[3].set_title('Closed loop rate error')
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(ORDER, rotation=35, ha='right')
    fig.suptitle(f'{ENG} engine on every attached data set', fontsize=7.5, color=NAVY, x=0.01, ha='left')
    fig.tight_layout()
    save_fig(fig, 'fig17_across_datasets')

    # Gamma against horizon, one panel per data set
    fig, axes = plt.subplots(1, len(ORDER), figsize=(1.8 * len(ORDER) + 0.6, 2.3), sharey=True, squeeze=False)
    for ax, d in zip(axes[0], ORDER):
        for folder in [RUNS] + sorted(glob.glob(f'{OTHER}/*')):
            key = {v: k for k, v in DNAME_DATA.items()}[d]
            Hd, _ = load_hz(folder, key)
            if len(Hd):
                hz_plot(Hd, 'gamma_1ms', F.HORIZONS, ax, False, [(ENGINE, 'ft'), (ENGINE, 'base'), ('ARX', 'base'), ('Persistence', 'base')])
                break
        ax.set_title(d); ax.axhline(0, color=GREY, lw=0.5)
    axes[0, 0].set_ylabel('Gamma, 1 ms window')
    h, l = axes[0, 0].get_legend_handles_labels()
    if h:
        axes[0, -1].legend(h, l, fontsize=5.3, loc='upper left', bbox_to_anchor=(1.01, 1))
    save_fig(fig, 'fig18_horizon_across_datasets')
''')

code(r'''
rows = []
def claim(ds, text, result, ok):
    rows.append(dict(data=ds, claim=text, result=result, verdict='supported' if ok else 'not supported'))

for ds in ORDER:
    eng, arx, per = (seed_mean(A1, 'rmse', data=ds, model=m)[0] for m in (ENGINE, 'ARX', 'Persistence'))
    if np.isfinite(eng) and np.isfinite(arx):
        claim(ds, f'{ENG} one step error is at most half of ARX', f'{eng:.3f} against {arx:.3f} mV', eng <= 0.5 * arx)
        claim(ds, f'{ENG} beats persistence one step', f'{eng:.3f} against {per:.3f} mV', eng < per)
    if len(AG):
        ge = seed_mean(AG, 'auroc', data=ds, name=ENGINE, detector=ENGINE)[0]
        g = AG[(AG.data == ds) & (AG.detector == 'classic')].groupby('name').auroc.mean()
        if np.isfinite(ge) and len(g):
            claim(ds, f'{ENG} gate beats every classic detector (event AUROC)', f'{ge:.3f} against {g.max():.3f} ({g.idxmax()})', ge > g.max())
    if len(AH) and (AH.data == ds).any():
        h = AH[AH.data == ds]
        gt = seed_mean(h, 'gamma', model=ENGINE, variant='ft')[0]
        gb = max(seed_mean(h, 'gamma', model=m)[0] for m in ('ARX', 'Persistence'))
        if np.isfinite(gt):
            claim(ds, f'Tuned {ENG} forecasts spikes 3 ms ahead better than ARX and persistence', f'{gt:.3f} against {gb:.3f}', gt > gb)
    if len(AC) and (AC.data == ds).any():
        c = AC[AC.data == ds]
        rb, rt = seed_mean(c, 'rate_err', model=ENGINE, variant='base')[0], seed_mean(c, 'rate_err', model=ENGINE, variant='ft')[0]
        if np.isfinite(rb) and np.isfinite(rt):
            claim(ds, f'Fine tuning lowers {ENG} closed loop rate error', f'{rb:.2f} to {rt:.2f}', rt < rb)
CLAIMS = pd.DataFrame(rows)
save_table(CLAIMS, 'table21_claims_across_datasets', 'Generality claims checked on every attached data set (means over seeds, held out currents)')
''')

md('## 9. Save everything')
code(r'''
for f in glob.glob(f'{RUNS}/*.lock') + glob.glob(f'{RUNS}/jobs_*.json'):
    os.remove(f)
shutil.rmtree(OTHER, ignore_errors=True)  # copies of other notebooks' results stay out of the zip
summary_txt = dict(data=D, mode='smoke' if SMOKE else 'full', minutes=round((time.time() - T_START) / 60, 1), models=MODELS, seeds=SEEDS,
                   gate_seeds=GATE_SEEDS, ft_seeds=FT_SEEDS, cfg=CFG, cfg_gate=CFG_GATE, cfg_ft=CFG_FT, cfg_hz=CFG_HZ, horizon=HORIZON,
                   verify=VERIFY, datasets_in_summary=ORDER, figures=len(glob.glob(f'{FIGS}/*.pdf')), tables=len(glob.glob(f'{TABS}/*.csv')))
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
    src = src.replace('__D__', D)
    c = dict(cell_type=kind, metadata={}, source=src.splitlines(keepends=True), id=f'c{i:02d}')
    if kind == 'code':
        c.update(execution_count=None, outputs=[])
    nb['cells'].append(c)
json.dump(nb, open(OUTFILE, 'w'), indent=1)
print(OUTFILE, 'cells', len(cells))
