"""Builds notebook 1 (corrective measures) as an .ipynb file."""
import json, sys

cells = []
md = lambda s: cells.append(('markdown', s.strip('\n')))
code = lambda s: cells.append(('code', s.strip('\n')))

md('''
# Notebook 1: corrective measures

Reruns the core experiments of the spike reconstruction paper with the fixes the review asked for: held out currents,
five seeds, simple baselines, the Stabilized RNN of Algorithm 1, closed loop checks against the simulator, noise sweeps
for every model, a corrected gate read out, measured efficiency and significance tests.

How to run on Kaggle: GPU on (T4 x2 or P100), Internet on only if you want the Brian2 check.
Run once with `SMOKE = True` (about 10 minutes), then set `SMOKE = False` and use Save Version, Save & Run All.
Everything lands in `/kaggle/working/nb1`, and the last cell zips it.
''')

code(r'''
SMOKE = True  # False for the full run

import os, sys, glob, json, time, shutil, subprocess, platform, warnings, importlib
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from IPython.display import display, FileLink
warnings.filterwarnings('ignore')
T_START = time.time()

KAGGLE = os.path.exists('/kaggle/working')
WORK = '/kaggle/working' if KAGGLE else os.path.abspath('work')
INPUT = '/kaggle/input' if KAGGLE else os.path.abspath('input')
OUT = os.path.join(WORK, 'nb1_smoke' if SMOKE else 'nb1')
RUNS, FIGS, TABS = (os.path.join(OUT, d) for d in ('runs', 'figures', 'tables'))
for d in (RUNS, FIGS, TABS):
    os.makedirs(d, exist_ok=True)
os.chdir(WORK)

n_gpus = torch.cuda.device_count()
device = 'cuda' if n_gpus else 'cpu'
print('python', platform.python_version(), '| torch', torch.__version__, '| numpy', np.__version__, '| pandas', pd.__version__)
print('gpus:', [torch.cuda.get_device_name(i) for i in range(n_gpus)] or 'none, using cpu')
print('mode:', 'smoke' if SMOKE else 'full', '| output:', OUT)

# no input files are needed: the data are simulated here
# a previous version of this notebook can be attached to resume, its finished runs are copied in
prev = sorted(glob.glob(f'{INPUT}/**/nb1/runs/*.json', recursive=True))
for f in prev:
    for ext in ('.json', '.pt'):
        src, dst = f[:-5] + ext, os.path.join(RUNS, os.path.basename(f)[:-5] + ext)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst)
print('finished runs found in attached inputs:', len(prev))

# brian2 is optional (Internet on). The newest brian2 asks for a newer numpy, and pip would swap numpy
# under this running kernel, which breaks scipy later. Pinning every installed package lets pip only add
# packages, so it picks an older brian2 that fits.
try:
    import brian2
except ImportError:
    pins = subprocess.run([sys.executable, '-m', 'pip', 'freeze', '--all'], capture_output=True, text=True).stdout
    with open('/tmp/pins.txt', 'w') as fh:
        fh.write('\n'.join(l for l in pins.splitlines() if '==' in l))
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'brian2', '-c', '/tmp/pins.txt'], capture_output=True)
    importlib.invalidate_caches()
try:
    import brian2
    HAVE_BRIAN = True
except Exception:
    HAVE_BRIAN = False
np_disk = subprocess.run([sys.executable, '-c', 'import numpy; print(numpy.__version__)'], capture_output=True, text=True).stdout.strip()
assert np_disk == np.__version__, f'numpy on disk {np_disk} differs from loaded {np.__version__}: restart the session and run again'
print('brian2 for the simulator check:', brian2.__version__ if HAVE_BRIAN else 'no (turn Internet on to include it)')
''')

code(r'''
CFG = dict(epochs=80, patience=15, stride=2, stride_val=4, sigmas=[1, 2.5, 5, 10, 20, 30])
SEEDS = [0, 1, 2, 3, 4]
NOISE_MODELS, NOISE_TRAIN, NOISE_SEEDS = ['LSTM', 'GRU', 'RNN', 'StabRNN'], [2.5, 5, 10, 20, 30], [0, 1, 2]
PER_GPU = 2  # training processes per GPU; batch 64 leaves room for two
if SMOKE:
    CFG.update(epochs=2, patience=2, stride=25, stride_val=50, sigmas=[5, 30])
    SEEDS, NOISE_MODELS, NOISE_TRAIN, NOISE_SEEDS = [0], ['GRU', 'StabRNN'], [10, 30], [0]
print(CFG, '| seeds', SEEDS)
''')

md('Shared code, written to files so background workers can import it.')
code('%%writefile spikelab.py\n' + open('spikelab.py').read())
code('%%writefile nb1_tasks.py\n' + open('nb1_tasks.py').read())

code(r'''
import importlib
import spikelab as S, nb1_tasks
importlib.reload(S); importlib.reload(nb1_tasks)
from scipy.stats import wilcoxon, friedmanchisquare, rankdata
from sklearn.decomposition import PCA
SCRIPT, TASKS = os.path.abspath('spikelab.py'), os.path.abspath('nb1_tasks.py')

NAVY, BLUE, ORANGE, RUST, GREY, LIGHT, SKY, PURPLE, GREEN = '#2C3E50', '#2E86C1', '#E67E22', '#A04000', '#95A5A6', '#F4F6F7', '#5DADE2', '#7D3C98', '#1E8449'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7,
                     'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.3, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left', 'axes.edgecolor': NAVY, 'axes.labelcolor': NAVY,
                     'xtick.color': NAVY, 'ytick.color': NAVY, 'text.color': NAVY, 'legend.frameon': False})
COL = {'LSTM': BLUE, 'GRU': ORANGE, 'RNN': GREEN, 'StabRNN': PURPLE, 'TCN': RUST, 'MLP': SKY, 'ARX': GREY, 'Persistence': '#BFC9CA'}
MARK = {'LSTM': 'o', 'GRU': 's', 'RNN': '^', 'StabRNN': 'v', 'TCN': 'D', 'MLP': 'P', 'ARX': 'x', 'Persistence': '+'}
LSTY = {'ARX': '--', 'Persistence': ':'}
PCOL = dict(zip(S.PHENOTYPES, [NAVY, BLUE, ORANGE, RUST, GREEN, PURPLE, SKY]))
ALL = S.MODELS + ['ARX', 'Persistence']
name = lambda m: S.NAMES.get(m, m)
STEP_S = S.STEP[1] / 1000
CL_S = (S.STEP[0] + S.STEP[1] - S.WARM_MS) / 1000  # stepped time scored in closed loop, after the warm up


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


def panel_letter(ax, s, x=-0.16, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left', color=NAVY)


def pm(m, s, d=2):
    if not np.isfinite(m):
        return ''
    return f'{m:.{d}f} ± {s:.{d}f}' if np.isfinite(s) else f'{m:.{d}f}'


def sci(m, s):
    return f'{m:.2e} ± {s:.1e}' if np.isfinite(s) else f'{m:.2e}'


def load_runs(prefix):
    out = {}
    for f in sorted(glob.glob(f'{RUNS}/{prefix}*.json')):
        r = json.load(open(f))
        out.setdefault(r['job']['model'], []).append(r)
    return out


def frame(R, key):
    rows = [dict(model=m, seed=r['job'].get('seed'), **x) for m, runs in R.items() for r in runs for x in r[key]]
    return pd.DataFrame(rows)


def summary(df, col, by=('model',), fmt=pm, d=2):
    s = df.groupby(list(by) + ['seed'], dropna=False)[col].mean().reset_index()
    g = s.groupby(list(by))[col].agg(['mean', 'std'])
    return g.apply(lambda r: fmt(r['mean'], r['std']) if fmt is sci else fmt(r['mean'], r['std'], d), axis=1)


def load_model(tag, m):
    if m == 'Persistence':
        net = nb1_tasks.Persistence()
    elif m == 'ARX':
        net = nb1_tasks.ARX()
    else:
        net = S.make_model(m)[0]
    if m != 'Persistence':
        net.load_state_dict(torch.load(f'{RUNS}/{tag}.pt', map_location=device))
    return net.to(device).eval()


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

print('helpers ready')
''')

md('## 1. Data: seven Izhikevich phenotypes, split by step current')
code(r'''
data = S.synthetic_dataset()
vs, is_ = S.fit_scalers(data['train'])
rows = []
for p, (a, b, c, d, v0) in S.PHENOTYPES.items():
    row = dict(phenotype=p, a=a, b=b, c=c, d=d, v0=v0)
    for split in S.SPLITS:
        row[f'spikes {split.replace("_", " ")}'] = sum(len(t['spikes']) for t in data[split] if t['phenotype'] == p)
    rows.append(row)
save_table(pd.DataFrame(rows), 'table01_phenotypes', 'Izhikevich parameters and spike counts in each split')

rows = []
for split, amps in S.SPLITS.items():
    n = sum(len(t['V']) - S.L for t in data[split])
    stride = CFG['stride'] if split == 'train' else CFG['stride_val'] if split == 'val' else 1
    rows.append(dict(split=split.replace('_', ' '), currents=', '.join(map(str, amps)), traces=len(data[split]),
                     windows=n, windows_used=-(-n // stride)))
save_table(pd.DataFrame(rows), 'table02_splits', 'Splits by step current; every test current is unseen in training')
print('V range', round(vs.lo, 1), round(vs.hi, 1), 'mV | I range', is_.lo, is_.hi)
''')

code(r'''
demo = S.make_traces('demo', [10])
t_ms = np.arange(len(demo[0]['V'])) * S.DT
fig, axes = plt.subplots(8, 1, figsize=(7.0, 7.2), sharex=True, gridspec_kw=dict(height_ratios=[1] * 7 + [0.55]))
for ax, t in zip(axes, demo):
    ax.plot(t_ms, t['V'], color=PCOL[t['phenotype']], lw=0.7)
    ax.set_ylabel(t['phenotype'], rotation=0, ha='right', va='center', fontweight='bold')
    ax.set_yticks([-60, 0])
axes[-1].plot(t_ms, demo[0]['I'], color=NAVY, lw=0.9)
axes[-1].set_ylabel('I', rotation=0, ha='right', va='center')
axes[-1].set_xlabel('Time (ms)')
axes[0].set_title('Membrane potential (mV) of the seven phenotypes at step current I = 10')
save_fig(fig, 'fig01_phenotypes')

amps = list(np.arange(1, 30.5, 0.5))
dense = S.make_traces('dense', amps)
rate = lambda sp: np.sum((sp >= S.STEP[0]) & (sp < S.STEP[0] + S.STEP[1])) / STEP_S
fig, ax = plt.subplots(figsize=(3.6, 2.7))
shade = {'train': LIGHT, 'val': '#D6EAF8', 'test_interp': '#FDEBD0', 'test_extrap': '#F6DDCC', 'test_far': '#E8DAEF'}
for split, c in shade.items():
    for a in S.SPLITS[split]:
        ax.axvspan(a - 0.35, a + 0.35, color=c, lw=0, zorder=0)
for p in S.PHENOTYPES:
    r = [rate(t['spikes']) for t in dense if t['phenotype'] == p]
    ax.plot(amps, r, color=PCOL[p], lw=1.0, label=p)
ax.set_xlabel('Step current I'); ax.set_ylabel('Firing rate during the step (Hz)')
ax.set_yscale('log')
from matplotlib.patches import Patch
h, l = ax.get_legend_handles_labels()
h += [Patch(color=shade[s]) for s in shade]; l += ['train', 'validation', 'test inside', 'test outside', 'test far']
ax.legend(h, l, ncol=2, fontsize=5.5, loc='lower right')
ax.set_title('Simulator firing rate and the split currents')
save_fig(fig, 'fig02_rate_vs_current_simulator')
''')

md('## 2. Simulator check against Brian2')
code(r'''
rows = []
ref = {t['phenotype']: t for t in S.make_traces('check', [10])}
if HAVE_BRIAN:
    from brian2 import NeuronGroup, StateMonitor, run, start_scope, ms, mV, prefs, defaultclock
    prefs.codegen.target = 'numpy'
    defaultclock.dt = S.DT * ms
    eqs = """dv/dt = (0.04/ms/mV)*v**2 + (5/ms)*v + 140*mV/ms - u + I : volt
    du/dt = pa*(pb*v - u) : volt/second
    I : volt/second
    pa : 1/second
    pb : 1/second
    pc : volt
    pd : volt/second"""
    for p, (a, b, c, d, v0) in S.PHENOTYPES.items():
        start_scope()
        g = NeuronGroup(1, eqs, threshold='v >= 30*mV', reset='v = pc; u += pd', method='euler')
        g.pa, g.pb, g.pc, g.pd = a / ms, b / ms, c * mV, d * mV / ms
        g.v, g.u = v0 * mV, b / ms * v0 * mV
        mon = StateMonitor(g, 'v', record=0)
        for amp, dur in ((0, S.STEP[0]), (10, S.STEP[1]), (0, S.STEP[2])):
            g.I = amp * mV / ms
            run(dur * ms)
        vb = np.asarray(mon.v[0] / mV)
        rows.append(dict(phenotype=p, max_abs_diff_mV=float(np.max(np.abs(vb - ref[p]['V']))),
                         spikes_brian2=len(S.detect_spikes(vb)), spikes_numpy=len(ref[p]['spikes'])))
else:
    rows = [dict(phenotype=p, max_abs_diff_mV=np.nan, spikes_brian2=np.nan, spikes_numpy=len(ref[p]['spikes'])) for p in ref]
save_table(pd.DataFrame(rows), 'table03_brian2_check', 'Vectorised NumPy simulator against Brian2 (Euler, dt 0.1 ms, I = 10)')
''')

md('## 3. Training: six models, five seeds, two baselines')
code(r'''
# runs copied from an earlier version: closed loop rescored from saved weights, ARX and persistence refitted
S.refresh_runs(RUNS, device)
jobs = [dict(tag=f'synth_{m}_s{s}', task='synth', model=m, seed=s, cfg=CFG, tasks=TASKS) for m in S.MODELS for s in SEEDS]
jobs += [dict(tag=f'base_{m}', task='baseline', model=m, seed=0, cfg=CFG, tasks=TASKS) for m in ('ARX', 'Persistence')]
S.launch(jobs, RUNS, SCRIPT, n_gpus, PER_GPU)
R = load_runs('synth_')
R.update(load_runs('base_'))
print({m: len(v) for m, v in R.items()})
''')

code(r'''
rows = []
for m in S.MODELS:
    runs = R.get(m, [])
    if not runs:
        continue
    ep = [r['epochs_run'] for r in runs]; bv = [r['best_val_mse'] for r in runs]; tm = [r['train_seconds'] / 60 for r in runs]
    rows.append(dict(model=name(m), parameters=runs[0]['n_params'], MACs_per_window=S.macs(m),
                     epochs=pm(np.mean(ep), np.std(ep, ddof=1) if len(ep) > 1 else np.nan, 1),
                     best_val_mse=sci(np.mean(bv), np.std(bv, ddof=1) if len(bv) > 1 else np.nan),
                     train_minutes=pm(np.mean(tm), np.std(tm, ddof=1) if len(tm) > 1 else np.nan, 1)))
save_table(pd.DataFrame(rows), 'table04_training', 'Model size and training (mean ± SD over seeds; early stopping on validation MSE)')

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for ax, key, title in zip(axes, ('train_mse', 'val_mse'), ('Training loss', 'Validation loss (held out currents 7 and 13)')):
    for m in S.MODELS:
        if m not in R:
            continue
        H = pd.concat([pd.DataFrame(r['history']).set_index('epoch')[key] for r in R[m]], axis=1)
        ax.plot(H.index, H.mean(1), color=COL[m], lw=1.0, label=name(m))
        ax.fill_between(H.index, H.min(1), H.max(1), color=COL[m], alpha=0.15, lw=0)
    ax.set_yscale('log'); ax.set_xlabel('Epoch'); ax.set_title(title)
axes[0].set_ylabel('MSE (normalised units)')
axes[1].legend(ncol=2)
panel_letter(axes[0], 'a'); panel_letter(axes[1], 'b', x=-0.08)
save_fig(fig, 'fig03_learning_curves')
''')

md('## 4. One step accuracy on held out currents')
code(r'''
OS = frame(R, 'one_step')
splits = ('val',) + S.TESTS
t = pd.DataFrame({s.replace('_', ' '): summary(OS[OS.split == s], 'rmse') for s in splits}).reindex(ALL).dropna(how='all')
t.insert(0, 'model', [name(m) for m in t.index])
save_table(t.reset_index(drop=True), 'table05_rmse_by_split', 'One step RMSE (mV) by split, mean ± SD over seeds')

held = OS[OS.split.isin(S.TESTS)]
# one step spike Gamma and jitter are left out: persistence scores Gamma 1 too, so they do not separate models
t = pd.DataFrame({'RMSE (mV)': summary(held, 'rmse'), 'MAE (mV)': summary(held, 'mae'), 'R2': summary(held, 'r2', d=4)}).reindex(ALL).dropna(how='all')
t.insert(0, 'model', [name(m) for m in t.index])
save_table(t.reset_index(drop=True), 'table06_one_step_heldout', 'One step accuracy on all held out currents (42 traces)')

mean_rmse = held[held.model.isin(S.MODELS)].groupby('model')['rmse'].mean()
BEST = mean_rmse.idxmin()
chi2, p, ranks = friedman(held, 'rmse', S.MODELS)
st = compare(held, 'rmse', BEST, [m for m in ALL if m != BEST])
st['test'] = 'Wilcoxon signed rank, one step RMSE'
st = pd.concat([pd.DataFrame([dict(comparison='Friedman across the six learned models', n=held.groupby(['phenotype', 'amp']).ngroups,
                                   median_diff=np.nan, p=p, r_rb=np.nan, p_holm=np.nan, test=f'chi2 = {chi2:.1f}')]), st])
save_table(st.round(5), 'table07_stats_one_step', f'Significance of one step RMSE differences, reference = lowest mean RMSE ({name(BEST)})')
print('best model:', name(BEST), '| mean ranks:', {name(k): round(v, 2) for k, v in ranks.items()})
''')

code(r'''
H = held.groupby(['model', 'phenotype'])['rmse'].mean().unstack()
H = H.reindex([m for m in ALL if m in H.index])[list(S.PHENOTYPES)]
fig, ax = plt.subplots(figsize=(4.2, 3.0))
im = ax.imshow(H.values, cmap='Blues', aspect='auto')
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        v = H.values[i, j]
        ax.text(j, i, f'{v:.1f}', ha='center', va='center', fontsize=5.5, color='white' if v > np.nanmax(H.values) * 0.6 else NAVY)
ax.set_xticks(range(H.shape[1])); ax.set_xticklabels(H.columns)
ax.set_yticks(range(H.shape[0])); ax.set_yticklabels([name(m) for m in H.index])
fig.colorbar(im, ax=ax, label='One step RMSE (mV)', shrink=0.8)
ax.set_title('Error by phenotype on held out currents')
save_fig(fig, 'fig04_rmse_heatmap')

net = load_model(f'synth_{BEST}_s0', BEST)
ex = [t for t in data['test_interp'] if t['amp'] == 11]
fig, axes = plt.subplots(7, 1, figsize=(7.0, 7.0), sharex=True)
for ax, t in zip(axes, ex):
    pred = S.one_step(net, t, vs, is_, device)
    ax.plot(t_ms, t['V'], color=NAVY, lw=0.9, label='simulator')
    ax.plot(t_ms[S.L:], pred, color=COL[BEST], lw=0.7, ls='--', label=f'{name(BEST)} one step')
    ax.set_ylabel(t['phenotype'], rotation=0, ha='right', va='center', fontweight='bold')
axes[0].legend(ncol=2, loc='upper right'); axes[-1].set_xlabel('Time (ms)')
axes[0].set_title(f'One step reconstruction at the held out current I = 11 ({name(BEST)}, seed 0)')
save_fig(fig, 'fig05_one_step_examples')

fig, ax = plt.subplots(figsize=(4.4, 2.6))
lag = (np.arange(150) - 50) * S.DT
for m in ALL:
    prof = [p for r in R.get(m, []) for ps in r['ste'].values() for p in ps]
    if prof:
        ax.plot(lag, np.mean(prof, 0), color=COL[m], ls=LSTY.get(m, '-'), lw=1.0, label=name(m))
ax.axvline(0, color=GREY, lw=0.6)
ax.set_xlabel('Time from spike peak (ms)'); ax.set_ylabel('Mean absolute error (mV)'); ax.set_yscale('log')
ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1)); ax.set_title('Where the one step error sits')
save_fig(fig, 'fig06_spike_triggered_error')
''')

md('## 5. Closed loop against the simulator: rates, intervals and attractors')
code(r'''
CL = frame(R, 'closed_loop')
CL['rate_err_pct'] = 100 * (CL.n_pred - CL.n_true).abs() / CL.n_true.clip(lower=1)
CL['isi_err_ms'] = (CL.isi_pred - CL.isi_true).abs()
t = pd.DataFrame({s.replace('_', ' '): summary(CL[CL.split == s], 'gamma', d=3) for s in ('train', 'val') + S.TESTS}).reindex(ALL).dropna(how='all')
t.insert(0, 'model', [name(m) for m in t.index])
save_table(t.reset_index(drop=True), 'table08_closed_loop_gamma', 'Closed loop coincidence factor Gamma (2 ms window) by split, scored after a warm up of true V to 30 ms into the step; 1 is perfect, 0 is chance')

hcl = CL[CL.split.isin(S.TESTS)]
t = pd.DataFrame({'count error': summary(hcl, 'count_err', d=1), 'rate error (%)': summary(hcl, 'rate_err_pct', d=1),
                  'ISI error (ms)': summary(hcl, 'isi_err_ms', d=2), 'van Rossum': summary(hcl, 'vr', d=2),
                  'first spike error (ms)': summary(hcl, 'latency_err', d=2)}).reindex(ALL).dropna(how='all')
t.insert(0, 'model', [name(m) for m in t.index])
save_table(t.reset_index(drop=True), 'table09_closed_loop_spikes', 'Closed loop spike train errors on held out currents')

at10 = CL[CL.amp == 10]
t = at10.groupby(['phenotype', 'model'])['isi_pred'].mean().unstack().reindex(columns=[m for m in ALL if m in at10.model.unique()])
t.columns = [f'{name(m)} ISI (ms)' for m in t.columns]
t.insert(0, 'simulator ISI (ms)', at10.groupby('phenotype')['isi_true'].first())
t = t.reindex(list(S.PHENOTYPES)).round(2).reset_index()
save_table(t, 'table10_period_check', 'Mean interspike interval at I = 10 after the warm up: simulator against closed loop models (the manuscript reported 4.30 ms for RS)')

inv = []
for m, g in hcl.groupby('model'):
    inv.append(dict(model=name(m), rate_err_Hz=float((g.n_pred - g.n_true).abs().mean() / CL_S),
                    isi_cv_err=float((g.isi_cv_pred - g.isi_cv_true).abs().mean()),
                    peak_err_mV=float((g.peak_pred - g.peak_true).abs().mean()),
                    trough_err_mV=float((g.trough_pred - g.trough_true).abs().mean())))
inv = pd.DataFrame(inv).set_index('model').reindex([name(m) for m in ALL]).dropna(how='all').round(3).reset_index()
save_table(inv, 'table11_invariants', 'Closed loop error in dynamical invariants on held out currents (mean absolute error)')
''')

code(r'''
show = [BEST] + [m for m in ('LSTM', 'StabRNN', 'RNN') if m != BEST][:2]
ex = [t for t in data['test_interp'] if t['amp'] == 11 and t['phenotype'] in ('RS', 'IB', 'FS')]
fig, axes = plt.subplots(len(ex), len(show), figsize=(7.0, 4.2), sharex=True, sharey=True)
for j, m in enumerate(show):
    if m not in R:
        continue
    roll = S.rollout(load_model(f'synth_{m}_s0', m), ex, vs, is_, device)
    for i, t in enumerate(ex):
        ax = axes[i, j]
        ax.axvspan(0, S.WARM_MS, color=LIGHT, lw=0, label='warm up (true V)' if i == 0 and j == 0 else None)
        ax.plot(t_ms, t['V'], color=NAVY, lw=0.8, label='simulator')
        ax.plot(t_ms, roll[i], color=COL[m], lw=0.8, label='closed loop')
        if i == 0:
            ax.set_title(name(m))
        if j == 0:
            ax.set_ylabel(f"{t['phenotype']}\nV (mV)")
        if i == len(ex) - 1:
            ax.set_xlabel('Time (ms)')
axes[0, 0].legend(fontsize=5.5, loc='upper right')
save_fig(fig, 'fig07_closed_loop_examples')

fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.6), sharex=True)
axes = axes.ravel()
for k, p in enumerate(S.PHENOTYPES):
    ax, d = axes[k], CL[CL.phenotype == p]
    for split in ('test_interp', 'test_extrap', 'test_far'):
        for a in S.SPLITS[split]:
            ax.axvspan(a - 0.4, a + 0.4, color='#FDEBD0', lw=0, zorder=0)
    tr = d.groupby('amp')['n_true'].first() / CL_S
    ax.plot(tr.index, tr.values, color=NAVY, lw=1.6, label='simulator', zorder=5)
    for m in S.MODELS:
        dm = d[d.model == m]
        if len(dm):
            g = (dm.n_pred / CL_S).groupby(dm.amp)
            ax.errorbar(g.mean().index, g.mean().values, yerr=g.std().fillna(0).values, color=COL[m], marker=MARK[m], ms=2.5, lw=0.8, capsize=0, label=name(m))
    ax.set_title(p)
    if k % 4 == 0:
        ax.set_ylabel('Rate (Hz)')
    if k >= 3:
        ax.set_xlabel('Step current I')
axes[3].tick_params(labelbottom=True)
axes[-1].axis('off')
h, l = axes[0].get_legend_handles_labels()
h.append(Patch(color='#FDEBD0')); l.append('held out current')
axes[-1].legend(h, l, loc='center', fontsize=6)
save_fig(fig, 'fig08_rate_vs_current_closed_loop')

g = hcl.groupby(['model', 'phenotype', 'amp'])[['isi_true', 'isi_pred']].mean().reset_index().dropna()
fig, ax = plt.subplots(figsize=(3.4, 3.2))
v = g[['isi_true', 'isi_pred']].to_numpy()
lims = [v.min() * 0.8, v.max() * 1.2] if len(v) else [1.0, 100.0]  # empty if no model fires twice in closed loop
if not len(v):
    ax.text(0.5, 0.5, 'no closed loop model fired twice\non a held out trace', transform=ax.transAxes, ha='center', va='center', color=GREY)
ax.plot(lims, lims, color=GREY, lw=0.7, ls='--')
for m in S.MODELS:
    d = g[g.model == m]
    ax.scatter(d.isi_true, d.isi_pred, s=9, color=COL[m], marker=MARK[m], label=name(m), alpha=0.85, lw=0)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lims); ax.set_ylim(lims)
tk = [t for t in (0.5, 1, 2, 5, 10, 20, 50, 100, 200) if lims[0] <= t <= lims[1]]
for a in (ax.xaxis, ax.yaxis):
    a.set_major_formatter(mticker.FormatStrFormatter('%g')); a.set_minor_formatter(mticker.NullFormatter())
ax.set_xticks(tk); ax.set_yticks(tk)
ax.set_xlabel('Simulator ISI (ms)'); ax.set_ylabel('Closed loop ISI (ms)'); ax.legend(fontsize=5.5)
ax.set_title('Interspike intervals on held out currents')
save_fig(fig, 'fig09_isi_scatter')

from mpl_toolkits.mplot3d import Axes3D  # noqa
tau = 20
ex = [t for t in data['test_interp'] if t['amp'] == 11 and t['phenotype'] in ('RS', 'IB', 'CH', 'FS')]
roll = S.rollout(load_model(f'synth_{BEST}_s0', BEST), ex, vs, is_, device)
fig = plt.figure(figsize=(7.0, 3.6))
seg = slice(int(S.WARM_MS / S.DT) + 2 * tau, int((S.STEP[0] + S.STEP[1]) / S.DT))  # model output only
for j, t in enumerate(ex):
    for i, (v, c, lab) in enumerate(((t['V'], NAVY, 'simulator'), (roll[j], COL[BEST], f'{name(BEST)} closed loop'))):
        ax = fig.add_subplot(2, 4, 1 + j + 4 * i, projection='3d')
        x = v[seg]; x1 = v[seg.start - tau:seg.stop - tau]; x2 = v[seg.start - 2 * tau:seg.stop - 2 * tau]
        ax.plot(x, x1, x2, color=c, lw=0.5)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.set_title(f"{t['phenotype']}, {lab}", fontsize=6)
fig.suptitle(f'Delay embedding V(t), V(t - 2 ms), V(t - 4 ms) of the Izhikevich model at I = 11', fontsize=7.5, color=NAVY)
save_fig(fig, 'fig10_delay_embedding_3d')
''')

md('## 6. Noise: every model, at test time and when trained on noisy data')
code(r'''
NZ = frame(R, 'noise')
base = OS[OS.split == 'test_interp'][['model', 'seed', 'phenotype', 'amp', 'rmse', 'gamma', 'jitter']].assign(sigma=0.0)
NZ = pd.concat([base, NZ], ignore_index=True)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
for m in ALL:
    d = NZ[NZ.model == m].groupby(['sigma', 'seed'])[['rmse', 'gamma']].mean().groupby('sigma')
    if not len(d):
        continue
    for ax, col in zip(axes, ('rmse', 'gamma')):
        mu, sd = d[col].mean(), d[col].std().fillna(0)
        ax.plot(mu.index, mu.values, color=COL[m], marker=MARK[m], ms=3, ls=LSTY.get(m, '-'), lw=1.0, label=name(m))
        ax.fill_between(mu.index, mu - sd, mu + sd, color=COL[m], alpha=0.12, lw=0)
axes[0].set_ylabel('RMSE against clean V (mV)'); axes[1].set_ylabel('Spike Gamma of the one step trace')
for ax in axes:
    ax.set_xlabel('Input noise SD (mV)')
axes[0].set_title('Clean trained models, noisy input'); axes[1].legend(ncol=2, fontsize=5.5)
panel_letter(axes[0], 'a'); panel_letter(axes[1], 'b')
save_fig(fig, 'fig11_noise_test_time')

t = NZ.groupby(['model', 'sigma', 'seed'])['rmse'].mean().groupby(['model', 'sigma']).agg(['mean', 'std'])
t = t.apply(lambda r: pm(r['mean'], r['std']), axis=1).unstack()
t = t.reindex([m for m in ALL if m in t.index]); t.columns = [f'sigma {c:g} mV' for c in t.columns]
t.insert(0, 'model', [name(m) for m in t.index])
save_table(t.reset_index(drop=True), 'table12_noise_test_time', 'RMSE (mV) against clean V when clean trained models see noisy input')
''')

code(r'''
njobs = [dict(tag=f'noisy_{m}_sig{sig:g}_s{s}', task='noisy', model=m, sigma=sig, seed=s, cfg=CFG, tasks=TASKS)
         for m in NOISE_MODELS for sig in NOISE_TRAIN for s in NOISE_SEEDS]
S.launch(njobs, RUNS, SCRIPT, n_gpus, PER_GPU)
NR = []
for f in glob.glob(f'{RUNS}/noisy_*.json'):
    r = json.load(open(f))
    NR += [dict(model=r['job']['model'], sigma=r['job']['sigma'], seed=r['job']['seed'], **row) for row in r['rows']]
NR = pd.DataFrame(NR)
g = NR.groupby(['model', 'sigma', 'seed'])[['rmse_clean', 'rmse_input', 'gamma', 'jitter']].mean().groupby(['model', 'sigma'])
t = pd.DataFrame({'input noise RMSE': g['rmse_input'].mean().round(2),
                  'output RMSE vs clean': g['rmse_clean'].apply(lambda s: pm(s.mean(), s.std())),
                  'spike Gamma': g['gamma'].apply(lambda s: pm(s.mean(), s.std(), 3)),
                  'jitter (ms)': g['jitter'].apply(lambda s: pm(s.mean(), s.std(), 3))}).reset_index()
t['model'] = t['model'].map(name)
save_table(t, 'table13_noise_trained', 'Models trained on noisy traces (the manuscript protocol), scored against the clean signal')

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
for m in NOISE_MODELS:
    d = NR[NR.model == m].groupby(['sigma', 'seed'])[['rmse_clean', 'gamma']].mean().groupby('sigma')
    for ax, col in zip(axes, ('rmse_clean', 'gamma')):
        mu, sd = d[col].mean(), d[col].std().fillna(0)
        ax.errorbar(mu.index, mu.values, yerr=sd.values, color=COL[m], marker=MARK[m], ms=3, lw=1.0, capsize=0, label=name(m))
sig = sorted(NR.sigma.unique())
axes[0].plot(sig, sig, color=GREY, ls='--', lw=0.8, label='input noise')
axes[0].set_ylabel('RMSE against clean V (mV)'); axes[1].set_ylabel('Spike Gamma against clean spikes')
for ax in axes:
    ax.set_xlabel('Training and test noise SD (mV)')
axes[0].legend(fontsize=5.5); axes[0].set_title('Denoising when trained on noisy data')
panel_letter(axes[0], 'a'); panel_letter(axes[1], 'b')
save_fig(fig, 'fig12_noise_trained')

t0 = [t for t in data['test_interp'] if t['amp'] == 11 and t['phenotype'] == 'RS'][0]
pair = [(m, s) for m in ('GRU', 'StabRNN') for s in (min(NOISE_TRAIN, key=lambda x: abs(x - 10)), max(NOISE_TRAIN))]
fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.4), sharex=True, sharey=True)
for ax, (m, s) in zip(axes.ravel(), pair):
    f = f'{RUNS}/noisy_{m}_sig{s:g}_s{NOISE_SEEDS[0]}.pt'
    if not os.path.exists(f):
        ax.axis('off'); continue
    net = S.make_model(m)[0]; net.load_state_dict(torch.load(f, map_location=device)); net.to(device).eval()
    Vn = t0['V'] + np.random.default_rng(5).normal(0, s, len(t0['V']))
    pred = S.one_step(net, t0, vs, is_, device, V_in=Vn)
    ax.plot(t_ms, Vn, color='#D5D8DC', lw=0.4, label='noisy input')
    ax.plot(t_ms, t0['V'], color=NAVY, lw=0.8, label='clean')
    ax.plot(t_ms[S.L:], pred, color=COL[m], lw=0.8, label=name(m))
    ax.set_title(f'{name(m)}, noise SD {s:g} mV')
axes[0, 0].legend(fontsize=5.5, ncol=3); axes[1, 0].set_xlabel('Time (ms)'); axes[1, 1].set_xlabel('Time (ms)')
save_fig(fig, 'fig13_noise_examples')
''')

md('## 7. Gate activations, read out correctly, and hidden state geometry')
code(r'''
X, near = [], []
for t in data['test_interp']:
    W = S.trace_windows(t['V'], t['I'], vs, is_)[::5]
    tgt = np.arange(S.L, len(t['V']))[::5]
    pk = np.round(t['spikes'] / S.DT).astype(int)
    near.append(np.array([np.min(np.abs(pk - k)) <= 10 if len(pk) else False for k in tgt]))
    X.append(W)
X, near = torch.from_numpy(np.concatenate(X)), np.concatenate(near)
rows, hist = [], {}
for m in ('LSTM', 'GRU'):
    if m not in R:
        continue
    net = load_model(f'synth_{m}_s0', m)
    diff = S.gate_check(net, X[:256].to(device))
    last = {}
    with torch.no_grad():
        for i in range(0, len(X), 1024):
            G, _ = S.gate_trace(net.rnn, X[i:i + 1024].to(device))
            for l, gd in G.items():
                for k, v in gd.items():
                    last.setdefault((l, k), []).append(v[:, -1].float().cpu().numpy())
    for (l, k), v in last.items():
        if k in 'gn':
            continue
        v = np.concatenate(v)
        hist[(m, l, k)] = v
        rows.append(dict(model=m, layer=l, gate=k, max_abs_diff=diff, mean_near_spike=float(v[near].mean()),
                         mean_between_spikes=float(v[~near].mean()), saturated_open=float((v > 0.95).mean()),
                         saturated_closed=float((v < 0.05).mean())))
save_table(pd.DataFrame(rows).round(4), 'table14_gates', 'Gate activations at the prediction step; max_abs_diff checks the recomputation against PyTorch')

GN = {'i': 'input gate', 'f': 'forget gate', 'o': 'output gate', 'r': 'reset gate', 'z': 'update gate'}
fig, axes = plt.subplots(4, 3, figsize=(7.0, 6.4), sharex=True, layout='constrained')
for i, (m, l) in enumerate([('LSTM', 1), ('LSTM', 2), ('GRU', 1), ('GRU', 2)]):
    ks = 'ifo' if m == 'LSTM' else 'rz'
    for j in range(3):
        ax = axes[i, j]
        if j >= len(ks) or (m, l, ks[j]) not in hist:
            ax.axis('off'); continue
        v = hist[(m, l, ks[j])]
        bins = np.linspace(0, 1, 41)
        ax.hist(v[~near].ravel(), bins=bins, density=True, color=GREY, alpha=0.7, label='between spikes')
        ax.hist(v[near].ravel(), bins=bins, density=True, color=ORANGE, alpha=0.6, label='within 1 ms of a spike')
        ax.set_title(f'{m} layer {l}, {GN[ks[j]]}')
        ax.set_yscale('log')
h, l = axes[0, 0].get_legend_handles_labels()
if h:
    axes[2, 2].legend(h, l, loc='center', fontsize=6.3)
axes[-1, 0].set_xlabel('Activation'); axes[-1, 1].set_xlabel('Activation')
save_fig(fig, 'fig14_gate_histograms')
''')

code(r'''
ex = [t for t in data['test_interp'] if t['amp'] == 11]
rows = []
fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.0))
for ax, m in zip(axes, ('LSTM', 'GRU', 'RNN', 'StabRNN')):
    if m not in R:
        ax.axis('off'); continue
    net = load_model(f'synth_{m}_s0', m)
    Hs, lab = [], []
    with torch.no_grad():
        for t in ex:
            W = torch.from_numpy(S.trace_windows(t['V'], t['I'], vs, is_)[::2]).to(device)
            Hs.append(net.rnn(W)[0][:, -1].float().cpu().numpy()); lab.append(t['phenotype'])
    pca = PCA(3).fit(np.concatenate(Hs))
    rows.append(dict(model=name(m), pc1=pca.explained_variance_ratio_[0], pc2=pca.explained_variance_ratio_[1],
                     pc3=pca.explained_variance_ratio_[2], pc1_to_3=pca.explained_variance_ratio_.sum()))
    for h, p in zip(Hs, lab):
        z = pca.transform(h)
        ax.plot(z[:, 0], z[:, 1], color=PCOL[p], lw=0.4, label=p)
    ax.set_title(name(m)); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
hl = {l: h for ax in axes for h, l in zip(*ax.get_legend_handles_labels())}
fig.legend(hl.values(), hl.keys(), loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=7)
fig.suptitle('Last layer hidden state over time at the held out current I = 11', x=0.01, y=1.08, ha='left', fontsize=7.5, fontweight='bold', color=NAVY)
save_fig(fig, 'fig15_hidden_pca')
save_table(pd.DataFrame(rows).round(3), 'table15_hidden_pca', 'Variance of the last layer hidden state explained by the first three principal components')
''')

md('## 8. Measured efficiency')
code(r'''
def bench(net, x, reps, dev):
    with torch.no_grad():
        for _ in range(10):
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

rows = []
torch.set_num_threads(1)
for m in ALL:
    if m not in R:
        continue
    tag = f'synth_{m}_s0' if m in S.MODELS else f'base_{m}'
    net = load_model(tag, m)
    row = dict(model=name(m), parameters=S.n_params(net), MACs_per_window=S.macs(m) if m in S.MODELS else 2 * S.L)
    if device == 'cuda':
        row['gpu_latency_ms'] = 1e3 * bench(net, torch.randn(1, S.L, 2, device='cuda'), 200, 'cuda')
        row['gpu_windows_per_s'] = 4096 / bench(net, torch.randn(4096, S.L, 2, device='cuda'), 20, 'cuda')
    cpu = net.to('cpu')
    row['cpu_latency_ms'] = 1e3 * bench(cpu, torch.randn(1, S.L, 2), 100 if not SMOKE else 20, 'cpu')
    row['realtime_factor_cpu'] = S.DT / row['cpu_latency_ms']
    row['heldout_rmse_mV'] = float(held[held.model == m]['rmse'].mean())
    rows.append(row)
torch.set_num_threads(os.cpu_count())
EFF = pd.DataFrame(rows)
save_table(EFF.round(4), 'table16_efficiency', 'Size, cost and measured latency per window (batch 1; CPU uses one thread). Real time factor = 0.1 ms sample period / latency')

fig, ax = plt.subplots(figsize=(3.6, 2.7))
for _, r in EFF.iterrows():
    m = [k for k in ALL if name(k) == r['model']][0]
    ax.scatter(r['cpu_latency_ms'], r['heldout_rmse_mV'], color=COL[m], marker=MARK[m], s=28, zorder=3, label=r['model'])
ax.axvline(S.DT, color=RUST, lw=0.7, ls='--'); ax.text(S.DT, ax.get_ylim()[0], ' one sample (0.1 ms)', color=RUST, fontsize=5.5, va='bottom')
ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1))
ax.set_xscale('log'); ax.set_xlabel('CPU latency per window, one thread (ms)'); ax.set_ylabel('Held out one step RMSE (mV)')
ax.set_title('Accuracy against cost')
save_fig(fig, 'fig16_accuracy_vs_latency')
''')

md('## 9. Manuscript claims against these results')
code(r'''
def cell(m, s, d=3):
    return pm(m, s, d)

half = (vs.hi - vs.lo) / 2
mse_norm = held[held.model.isin(S.MODELS)].assign(mse=lambda d: (d.rmse / half) ** 2).groupby('model')['mse'].mean()
p_ratio = R['GRU'][0]['n_params'] / R['LSTM'][0]['n_params'] if 'GRU' in R and 'LSTM' in R else np.nan
jit = held.groupby('model')['jitter'].mean()
rs = at10[at10.phenotype == 'RS'].groupby('model')['isi_pred'].mean()
nt = NR.groupby(['model', 'sigma'])['gamma'].mean()
stab = st.set_index('comparison')
rows = [
    dict(claim='All models reach MSE about 1e-4 on clean data',
         result='; '.join(f'{name(m)} {v:.1e}' for m, v in mse_norm.items()), where='table06 (held out, normalised units)'),
    dict(claim='GRU has about 25% fewer parameters than LSTM', result=f'GRU/LSTM = {p_ratio:.3f} ({100 * (1 - p_ratio):.0f}% fewer)', where='table04'),
    dict(claim='Spike timing jitter below 0.02 ms', result='; '.join(f'{name(m)} {v:.3f} ms' for m, v in jit.items() if m in S.MODELS + ['Persistence']),
         where='one step, held out; persistence (a copy of the last sample) is shown for scale'),
    dict(claim='LSTM period 4.30 ms for RS at I = 10',
         result=f"simulator {at10[at10.phenotype == 'RS']['isi_true'].iloc[0]:.2f} ms; " + '; '.join(f'{name(m)} {v:.2f} ms' for m, v in rs.items() if m in S.MODELS),
         where='table10'),
    dict(claim='Gated models stay robust up to 30 mV, Stabilized RNN fails at 20 mV',
         result='; '.join(f'{name(m)} Gamma at {s:g} mV = {v:.2f}' for (m, s), v in nt.items() if s >= 20), where='table13'),
    dict(claim='Stabilized RNN matches the gated models on clean data',
         result='; '.join(f"{k}: p_holm = {stab.loc[k, 'p_holm']:.3g}" for k in stab.index if 'Stabilized' in k), where='table07'),
    dict(claim='Models internalise the limit cycle',
         result='closed loop Gamma on held out currents: ' + '; '.join(f'{name(m)} {v:.2f}' for m, v in hcl.groupby('model')['gamma'].mean().items() if m in S.MODELS),
         where='table08, table09'),
]
save_table(pd.DataFrame(rows), 'table17_claims_check', 'Claims in the submitted manuscript set against the rerun')
''')

md('## 10. Save everything')
code(r'''
for f in glob.glob(f'{RUNS}/*.lock') + glob.glob(f'{RUNS}/jobs_*.json'):
    os.remove(f)
summary_txt = dict(mode='smoke' if SMOKE else 'full', minutes=round((time.time() - T_START) / 60, 1), best_model=BEST,
                   figures=len(glob.glob(f'{FIGS}/*.pdf')), tables=len(glob.glob(f'{TABS}/*.csv')), cfg=CFG, seeds=SEEDS)
json.dump(summary_txt, open(f'{OUT}/summary.json', 'w'), indent=1)
zip_path = shutil.make_archive(OUT + '_results', 'zip', OUT)
print(summary_txt)
print(zip_path, f'{os.path.getsize(zip_path) / 1e6:.1f} MB')
display(FileLink(os.path.relpath(zip_path, WORK)))
''')

nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(
    kernelspec=dict(display_name='Python 3', language='python', name='python3'),
    language_info=dict(name='python'), kaggle=dict(accelerator='gpu', isInternetEnabled=True, isGpuEnabled=True)),
    cells=[])
for i, (kind, src) in enumerate(cells):
    c = dict(cell_type=kind, metadata={}, source=src.splitlines(keepends=True), id=f'c{i:02d}')
    if kind == 'code':
        c.update(execution_count=None, outputs=[])
    nb['cells'].append(c)
json.dump(nb, open(sys.argv[1], 'w'), indent=1)
print('cells', len(cells))
