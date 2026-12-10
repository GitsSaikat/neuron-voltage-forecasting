"""Builds notebook 7 (faithfulness, improved): python build_nb7.py out.ipynb"""
import json, sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = os.path.join(HERE, '..', '..', 'kaggle', 'code')
cells = []
md = lambda s: cells.append(('markdown', s.strip('\n')))
code = lambda s: cells.append(('code', s.strip('\n')))

md('''
# Notebook 7: faithfulness, improved

The engines forecast spikes well for a few milliseconds and lose timing when they run free. This notebook tries to
move the first limit and explains the second, on every data set whose saved models are attached.

1. Seed ensembles: the mean of the saved seeds, fed back as one model. No training.
2. Short rollout fine tuning: starting from the noisy input tuned weights of notebooks 3 to 6, the model runs on its own
   output for up to 3 ms (current known) and every step is scored, with extra weight within 1 ms of a true spike.
   The best epoch on validation Gamma 3 ms ahead is kept; the start weights can win.
3. A ceiling: the simulators themselves rerun after a 0.01 to 1 mV kick or with weak current noise. How fast does
   their own spike timing drift? A model cannot be held to a closed loop standard the true system does not meet.

Scoring is the horizon benchmark of notebook 3, limited to 0.1 to 5 ms. Single model numbers come from the attached
horizon runs, so every comparison uses the same traces and code.

How to run on Kaggle: GPU on (T4 x2), Internet off. Attach the outputs of notebooks 1 and 3 (Izhikevich), 4 (AdEx),
5 (motor cortex) and 6 (Allen, causal), plus the `spike-eswa-m1` and `spike-eswa-allen-causal` datasets. Any data set
whose inputs are missing is skipped. Run once with `SMOKE = True`, then set `SMOKE = False` and use Save Version,
Save & Run All (about 4 h). Everything lands in `/kaggle/working/nb7`, and the last cell zips it.
''')

code(r'''
SMOKE = True  # False for the full run

import os, sys, glob, json, time, shutil, platform, warnings
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from IPython.display import display, FileLink
warnings.filterwarnings('ignore')
T_START = time.time()

KAGGLE = os.path.exists('/kaggle/working')
WORK = '/kaggle/working' if KAGGLE else os.path.abspath('work')
INPUT = '/kaggle/input' if KAGGLE else os.path.abspath('input')
OUT = os.path.join(WORK, 'nb7_smoke' if SMOKE else 'nb7')
RUNS, FIGS, TABS = (os.path.join(OUT, d) for d in ('runs', 'figures', 'tables'))
for d in (RUNS, FIGS, TABS):
    os.makedirs(d, exist_ok=True)
os.chdir(WORK)
n_gpus = torch.cuda.device_count()
device = 'cuda' if n_gpus else 'cpu'
print('python', platform.python_version(), '| torch', torch.__version__, '| numpy', np.__version__, '| pandas', pd.__version__)
print('gpus:', [torch.cuda.get_device_name(i) for i in range(n_gpus)] or 'none, using cpu')
print('mode:', 'smoke' if SMOKE else 'full', '| output:', OUT)

EVAL_MODELS = ['GRU', 'TCN', 'MLP']
SRC = {'synth': ['nb1', 'nb3'], 'adex': ['gen_adex'], 'm1': ['gen_m1'], 'allen': ['gen_allen']}
def bring(d):
    n = 0
    for nb in SRC[d]:
        for f in glob.glob(f'{INPUT}/**/{nb}/runs/*.json', recursive=True):
            b = os.path.basename(f)
            keep = b.startswith(f'hz_{d}_') or any(b.startswith(p) for m in EVAL_MODELS for p in (f'{d}_{m}_s', f'ft_{d}_{m}_s'))
            if not keep or os.path.exists(f'{RUNS}/{b}'):
                continue
            shutil.copy(f, RUNS); n += 1
            if os.path.exists(f[:-5] + '.pt') and not b.startswith('hz_'):
                shutil.copy(f[:-5] + '.pt', RUNS)
    return n

DIRS = {}
hits = sorted(glob.glob(f'{INPUT}/**/m1_sweeps.npz', recursive=True))
if hits:
    DIRS['m1'] = os.path.dirname(hits[0])
for h in sorted(glob.glob(f'{INPUT}/**/allen_meta.json', recursive=True)):
    if json.load(open(h)).get('resample') == 'causal':
        DIRS['allen'] = os.path.dirname(h)
DATASETS = []
for d in SRC:
    n = bring(d)
    ok = os.path.exists(f'{RUNS}/ft_{d}_GRU_s0.pt') and (d in ('synth', 'adex') or d in DIRS)
    print(f'{d}: {n} files' + ('' if ok else ' | skipped: ' + ('no saved models' if not os.path.exists(f"{RUNS}/ft_{d}_GRU_s0.pt") else 'data set not attached')))
    if ok:
        DATASETS.append(d)
assert DATASETS, 'attach at least the outputs of notebooks 1 and 3'
# an earlier version of this notebook can be attached to resume
for f in glob.glob(f'{INPUT}/**/nb7/runs/*.json', recursive=True):
    for ext in ('.json', '.pt'):
        if os.path.exists(f[:-5] + ext) and not os.path.exists(f'{RUNS}/{os.path.basename(f)[:-5]}{ext}'):
            shutil.copy(f[:-5] + ext, RUNS)
print('data sets in this run:', DATASETS)
''')

md('Shared code, written to files so background workers can import it.')
for f, d in (('spikelab.py', SHARED), ('nb2_tasks.py', SHARED), ('nb3_tasks.py', SHARED), ('gen_tasks.py', HERE), ('nb7_tasks.py', HERE)):
    code(f'%%writefile {f}\n' + open(os.path.join(d, f)).read())

code(r'''
import importlib
sys.path.insert(0, WORK)
import spikelab as S, nb3_tasks as F, gen_tasks as T, nb7_tasks as N
for mod in (S, F, T, N):
    importlib.reload(mod)
from scipy.stats import wilcoxon, rankdata
SCRIPT, TASKS = os.path.abspath('spikelab.py'), os.path.abspath('nb7_tasks.py')

ROLL_MODELS, ROLL_SEEDS = ['GRU', 'TCN'], [0, 1, 2]
REAL = ('m1', 'allen')
CFG = {d: dict(crop=[500, 7000]) if d in REAL else {} for d in SRC}
CFG_ROLL = dict(K0=5, K=30, epochs=4, lr=1e-4, noise=0.5, spike_weight=4.0, slack=0.25)
STRIDE = {'synth': 4, 'adex': 4, 'm1': 16, 'allen': 16}
CEIL = dict(kicks=[0.01, 0.1, 1.0], noises=[0.005, 0.01, 0.02], repeats=5)
PER_GPU = 2
if SMOKE:
    EVAL_MODELS, ROLL_MODELS, ROLL_SEEDS = ['GRU'], ['GRU'], [0]
    CFG_ROLL.update(K0=3, K=5, epochs=1)
    STRIDE = {d: 60 for d in STRIDE}
    for d in CFG:
        CFG[d].update(max_traces=2, max_val=2)
        if d in REAL:
            CFG[d]['crop'] = [500, 2500]
    CEIL = dict(kicks=[0.1], noises=[0.01], repeats=1)
print('roll', CFG_ROLL, '| strides', STRIDE, '| ceiling', CEIL)

DN = {'synth': 'Izhikevich', 'adex': 'AdEx', 'm1': 'Motor cortex', 'allen': 'Allen'}
NAVY, BLUE, ORANGE, RUST, GREY, LIGHT, SKY, PURPLE, GREEN = '#2C3E50', '#2E86C1', '#E67E22', '#A04000', '#95A5A6', '#F4F6F7', '#5DADE2', '#7D3C98', '#1E8449'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7,
                     'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.3, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left', 'axes.edgecolor': NAVY, 'axes.labelcolor': NAVY,
                     'xtick.color': NAVY, 'ytick.color': NAVY, 'text.color': NAVY, 'legend.frameon': False})
COL = {'GRU': ORANGE, 'TCN': RUST, 'MLP': SKY, 'LSTM': BLUE, 'RNN': GREEN, 'StabRNN': PURPLE, 'ARX': GREY, 'Persistence': '#BFC9CA'}
VNAME = {'base': 'saved', 'ft': 'noisy input tuned', 'roll': 'rollout tuned', 'ens_base': 'ensemble, saved',
         'ens_ft': 'ensemble, noisy input tuned', 'ens_roll': 'ensemble, rollout tuned'}
VSTYLE = {'base': (':', 0.55), 'ft': ('--', 0.3), 'roll': ('-', 0.0), 'ens_base': (':', 0.2), 'ens_ft': ('-.', 0.1), 'ens_roll': ('-', -0.25)}
ms = lambda h: h * S.DT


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


def pm(m, s, d=3):
    if not np.isfinite(m):
        return ''
    return f'{m:.{d}f} ± {s:.{d}f}' if np.isfinite(s) else f'{m:.{d}f}'


def holm(p):
    p = np.asarray(p, float)
    order, out, run = np.argsort(p), np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i])
        out[i] = min(1.0, run)
    return out


def paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    if len(d) < 6 or np.allclose(d, 0):
        return np.nan, np.nan, len(d)
    nz = d[d != 0]
    rk = rankdata(np.abs(nz))
    return float(wilcoxon(d).pvalue), float((rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum()), len(d)


def job(task, tag, **kw):
    return dict(task=task, tag=tag, tasks=TASKS, **kw)


def kw(d):
    return dict(data=d, **({f'{d}_dir': DIRS[d]} if d in REAL else {}))

print('helpers ready')
''')

md('## 1. The simulator ceiling (no GPU needed)')
code(r'''
CE = []
for d in [x for x in ('synth', 'adex') if x in DATASETS]:
    if d == 'synth':  # the rerun code must reproduce the simulator of notebook 1 exactly
        tests = N.held(S.synthetic_dataset())
        V0 = N.izh_run([t['phenotype'] for t in tests], np.stack([t['I'] for t in tests]))
        assert np.allclose(V0, np.stack([t['V'] for t in tests])), 'Izhikevich rerun differs from the simulator'
    else:
        tests = N.held(T.adex_dataset())
        V0 = N.adex_run([t['phenotype'] for t in tests], np.stack([t['I'] for t in tests]))
        assert np.allclose(V0, np.stack([t['V'] for t in tests])), 'AdEx rerun differs from the simulator'
    t0 = time.time()
    CE += [dict(r, data=DN[d]) for r in N.ceiling(d, **CEIL)]
    print(DN[d], f'ceiling runs done in {time.time() - t0:.0f} s')
CE = pd.DataFrame(CE)
if len(CE):
    g = CE.groupby(['data', 'perturbation', 'size']).agg(gamma=('gamma', 'mean'), gamma_sd=('gamma', 'std'), rate_err=('rate_err', 'mean')).reset_index()
    g['Gamma (1 ms)'] = [pm(a, b) for a, b in zip(g.gamma, g.gamma_sd)]
    save_table(g[['data', 'perturbation', 'size', 'Gamma (1 ms)', 'rate_err']].rename(columns={'rate_err': 'rate error'}).round(3),
               'table01_ceiling', 'The true simulator rerun after a small perturbation: spike Gamma (1 ms) against the unperturbed run over the scored part of held out traces')
''')

md('## 2. Jobs: seed ensembles and short rollout fine tuning')
code(r'''
def members(d, m, v):
    pre = f'{d}_{m}_s' if v == 'base' else f'{v}_{d}_{m}_s' if v == 'ft' else f'roll_{d}_{m}_s'
    return sorted(os.path.basename(f)[:-3] for f in glob.glob(f'{RUNS}/{pre}*.pt'))

rjobs = []
for d in DATASETS:
    for m in ROLL_MODELS:
        for s in ROLL_SEEDS:
            st = f'ft_{d}_{m}_s{s}'
            if os.path.exists(f'{RUNS}/{st}.pt'):
                rjobs.append(job('roll', f'roll_{d}_{m}_s{s}', model=m, seed=s, start=st,
                                 cfg=dict(CFG[d], **CFG_ROLL, stride=STRIDE[d], bs=128 if d in REAL else 64), **kw(d)))
ejobs = []
for d in DATASETS:
    for m in EVAL_MODELS:
        for v in ('base', 'ft'):
            mem = members(d, m, v)
            if len(mem) >= 2:
                ejobs.append(job('ens', f'ens_{d}_{v}_{m}', model=m, variant=f'ens_{v}', members=mem, cfg=CFG[d], **kw(d)))
alljobs = sorted(rjobs, key=lambda j: (j['data'] not in REAL, j['model'] != 'GRU')) + sorted(ejobs, key=lambda j: (j['data'] not in REAL, -len(j['members'])))
print(len(rjobs), 'rollout jobs and', len(ejobs), 'ensemble jobs')
S.launch(alljobs, RUNS, SCRIPT, n_gpus, PER_GPU)

# ensembles of the rollout tuned seeds
ejobs2 = []
for d in DATASETS:
    for m in ROLL_MODELS:
        mem = members(d, m, 'roll')
        if len(mem) >= 2:
            ejobs2.append(job('ens', f'ens_{d}_roll_{m}', model=m, variant='ens_roll', members=mem, cfg=CFG[d], **kw(d)))
print(len(ejobs2), 'ensembles of rollout tuned seeds')
S.launch(ejobs2, RUNS, SCRIPT, n_gpus, PER_GPU)
''')

code(r'''
def load_all():
    H, C, O = [], [], []
    for d in DATASETS:
        for f in sorted(glob.glob(f'{RUNS}/hz_{d}_*.json')):  # single models from notebooks 3 to 6
            r = json.load(open(f)); j = r['job']
            if j.get('cfg', {}).get('max_traces') and not SMOKE:
                continue
            k = dict(data=DN[d], model=j['model'], variant=j['variant'], seed=j['seed'])
            H += [dict(k, **x) for x in r['horizon'] if x['h'] in N.SHORT and 'gamma_1ms' in x]
            C += [dict(k, **x) for x in r['closed_loop']]
        for f in sorted(glob.glob(f'{RUNS}/roll_{d}_*.json')) + sorted(glob.glob(f'{RUNS}/ens_{d}_*.json')):
            r = json.load(open(f)); j = r['job']
            k = dict(data=DN[d], model=j['model'], variant=j.get('variant', 'roll'), seed=j.get('seed', 0))
            H += [dict(k, **x) for x in r['horizon']]
            C += [dict(k, **x) for x in r['closed_loop']]
            O += [dict(k, **x) for x in r.get('one_step', [])]
    H, C, O = pd.DataFrame(H), pd.DataFrame(C), pd.DataFrame(O)
    return H, C, O

H, C, O = load_all()
if SMOKE and len(H):  # smoke runs score only a few traces: compare on those
    keep = H[H.variant.isin(['roll', 'ens_ft'])][['data', 'phenotype', 'amp']].drop_duplicates()
    H = H.merge(keep, on=['data', 'phenotype', 'amp'])
    C = C.merge(keep, on=['data', 'phenotype', 'amp'])
print('horizon rows', len(H), '| closed loop rows', len(C))
ORDER = [DN[d] for d in DATASETS]
label = lambda m, v: (S.NAMES.get(m, m) if m in ('ARX', 'Persistence') else f'{S.NAMES.get(m, m)}, {VNAME[v]}')
if len(H):
    H['label'] = [label(m, v) for m, v in zip(H.model, H.variant)]
    C['label'] = [label(m, v) for m, v in zip(C.model, C.variant)]
''')

md('## 3. Did the rollout fine tuning and the ensembles help?')
code(r'''
R = [json.load(open(f)) for d in DATASETS for f in sorted(glob.glob(f'{RUNS}/roll_{d}_*.json'))]
rows = []
for r in R:
    j = r['job']
    rows.append(dict(data=DN[j['data']], model=j['model'], seed=j['seed'], **{'epoch kept': r['best_epoch'],
                     'val Gamma 3 ms, start': round(r['start_val_gamma'], 3), 'val Gamma 3 ms, kept': round(r['best_val_gamma'], 3),
                     'val one step, start': round(r['history'][0]['val_rmse'], 3),
                     'val one step, kept': round(r['history'][r['best_epoch']]['val_rmse'], 3)}))
save_table(pd.DataFrame(rows), 'table02_rollout_choice', 'Short rollout fine tuning: epoch kept on validation Gamma (1 ms) 3 ms ahead (0 = start weights kept), and validation one step RMSE (mV)')

if R:
    fig, axes = plt.subplots(1, len(ORDER), figsize=(1.8 * len(ORDER) + 0.6, 2.2), sharey=False, squeeze=False)
    for ax, ds in zip(axes[0], ORDER):
        for r in R:
            j = r['job']
            if DN[j['data']] != ds:
                continue
            h = pd.DataFrame(r['history'])
            ax.plot(h.epoch, h.val_gamma, color=COL[j['model']], marker='o', ms=2, lw=0.8, label=j['model'] if j['seed'] == ROLL_SEEDS[0] else None)
        ax.set_title(ds); ax.set_xlabel('Epoch (0 = start)')
    axes[0, 0].set_ylabel('Validation Gamma, 3 ms ahead'); axes[0, 0].legend(fontsize=5.5)
    save_fig(fig, 'fig01_rollout_curves')

VARS = [(m, v) for m in EVAL_MODELS for v in ('base', 'ft', 'roll', 'ens_base', 'ens_ft', 'ens_roll')] + [('ARX', 'base'), ('Persistence', 'base')]
def gtable(col, d=3):
    rows = []
    for ds in ORDER:
        for m, v in VARS:
            x = H[(H.data == ds) & (H.model == m) & (H.variant == v)]
            if not len(x):
                continue
            row = dict(data=ds, model=label(m, v))
            for h in N.SHORT:
                s = x[x.h == h].groupby('seed')[col].mean()
                if len(s):
                    row[f'{ms(h):g} ms'] = pm(s.mean(), s.std(ddof=1) if len(s) > 1 else np.nan, d)
            rows.append(row)
    return pd.DataFrame(rows)

if len(H):
    save_table(gtable('gamma_1ms'), 'table03_gamma_short', 'Spike Gamma (1 ms window) of the h ahead trace on held out traces (mean ± SD over seeds; ensembles are one model)')
    save_table(gtable('rmse', 2), 'table04_rmse_short', 'RMSE (mV) of the h ahead prediction on held out traces')
''')

code(r'''
def per_trace(ds, m, v, h, col='gamma_1ms'):
    x = H[(H.data == ds) & (H.model == m) & (H.variant == v) & (H.h == h)]
    return x.groupby(['phenotype', 'amp'])[col].mean()

rows = []
for ds in ORDER:
    for h in (10, 20, 30, 50):
        pairs = [(('GRU', 'roll'), ('GRU', 'ft'), 'rollout tuning against noisy input tuning'),
                 (('GRU', 'ens_ft'), ('GRU', 'ft'), 'ensemble against single seeds'),
                 (('GRU', 'ens_roll'), ('GRU', 'ft'), 'rollout ensemble against noisy input tuning'),
                 (('TCN', 'roll'), ('TCN', 'ft'), 'rollout tuning against noisy input tuning'),
                 (('GRU', 'ens_roll'), ('Persistence', 'base'), 'against persistence'),
                 (('GRU', 'ens_roll'), ('ARX', 'base'), 'against ARX')]
        for a, b, what in pairs:
            pa, pb = per_trace(ds, *a, h), per_trace(ds, *b, h)
            if not len(pa) or not len(pb):
                continue
            j = pa.index.intersection(pb.index)
            p, r, n = paired(pa[j], pb[j])
            rows.append(dict(data=ds, horizon_ms=ms(h), comparison=f'{label(*a)} vs {label(*b)}', what=what, n=n,
                             a=float(pa[j].mean()), b=float(pb[j].mean()), p=p, r_rb=r))
ST = pd.DataFrame(rows)
if len(ST):
    ST['p_holm'] = holm(ST['p'].fillna(1.0))
    save_table(ST.round(5), 'table05_stats', 'Gamma (1 ms) comparisons on per trace values averaged over seeds; Wilcoxon signed rank, Holm corrected over all rows (r > 0: first model higher)')
''')

code(r'''
if len(H):
    fig, axes = plt.subplots(1, len(ORDER), figsize=(1.9 * len(ORDER) + 1.2, 2.5), sharey=True, squeeze=False)
    show = [('GRU', 'base'), ('GRU', 'ft'), ('GRU', 'roll'), ('GRU', 'ens_roll'), ('TCN', 'roll'), ('ARX', 'base'), ('Persistence', 'base')]
    for ax, ds in zip(axes[0], ORDER):
        for m, v in show:
            x = H[(H.data == ds) & (H.model == m) & (H.variant == v)]
            if not len(x):
                continue
            g = x.groupby(['h', 'seed']).gamma_1ms.mean().groupby('h').agg(['mean', 'std'])
            ls, f = VSTYLE.get(v, ('-', 0)) if m not in ('ARX', 'Persistence') else ('--' if m == 'ARX' else ':', 0)
            ax.errorbar(ms(g.index.values), g['mean'], yerr=g['std'].fillna(0), color=shade(COL[m], f), ls=ls, marker='o', ms=2, lw=0.9, capsize=0, label=label(m, v))
        ax.set_xscale('log'); ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%g')); ax.set_title(ds)
        ax.axhline(0, color=GREY, lw=0.5); ax.set_xlabel('Horizon (ms)')
    axes[0, 0].set_ylabel('Gamma, 1 ms window')
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    axes[0, -1].legend(h_, l_, fontsize=5.3, loc='upper left', bbox_to_anchor=(1.01, 1))
    save_fig(fig, 'fig02_gamma_vs_horizon')

    # gain at 2 and 3 ms over the noisy input tuned single model
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for ax, h in zip(axes, (20, 30)):
        x = np.arange(len(ORDER)); k = 0
        for m, v in (('GRU', 'roll'), ('GRU', 'ens_ft'), ('GRU', 'ens_roll'), ('TCN', 'roll')):
            vals = []
            for ds in ORDER:
                a, b = per_trace(ds, m, v, h), per_trace(ds, m, 'ft', h)
                j = a.index.intersection(b.index)
                vals.append(float((a[j] - b[j]).mean()) if len(j) else np.nan)
            ax.bar(x + (k - 1.5) * 0.2, vals, 0.19, color=shade(COL[m], VSTYLE[v][1]), label=label(m, v)); k += 1
        ax.axhline(0, color=NAVY, lw=0.5); ax.set_xticks(x); ax.set_xticklabels(ORDER, rotation=30, ha='right')
        ax.set_title(f'Change in Gamma {ms(h):g} ms ahead, against noisy input tuning')
    axes[0].set_ylabel('Gamma difference'); axes[1].legend(fontsize=5.5)
    save_fig(fig, 'fig03_gain_over_tuned')
''')

code(r'''
# rank of every model among the learned ones, 3 ms ahead, best variant per model
if len(H):
    x = H[(H.h == 30) & ~H.model.isin(['ARX', 'Persistence'])]
    best = x.groupby(['data', 'model', 'variant', 'seed']).gamma_1ms.mean().groupby(['data', 'model', 'variant']).mean()
    tab = best.groupby(['data', 'model']).max().unstack('data').reindex(columns=ORDER)
    fig, ax = plt.subplots(figsize=(4.0, 0.3 * len(tab) + 1.1))
    im = ax.imshow(tab.values, cmap='Blues', vmin=0, vmax=max(0.3, np.nanmax(tab.values)), aspect='auto')
    rk = tab.rank(ascending=False)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f'{v:.2f} ({int(rk.values[i, j])})', ha='center', va='center', fontsize=5.4, color='white' if v > 0.6 * np.nanmax(tab.values) else NAVY)
    ax.set_xticks(range(tab.shape[1])); ax.set_xticklabels(tab.columns, rotation=30, ha='right')
    ax.set_yticks(range(tab.shape[0])); ax.set_yticklabels([S.NAMES.get(m, m) for m in tab.index])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title('Best Gamma 3 ms ahead per model (rank)')
    save_fig(fig, 'fig04_rank_heatmap')
    t = tab.round(3).reset_index().rename(columns={'model': 'model (best variant)'})
    save_table(t, 'table06_best_per_model', 'Best Gamma (1 ms) 3 ms ahead per model over its variants (saved, tuned, rollout, ensembles); models without new variants show their notebook 3 to 6 values')
''')

md('## 4. Closed loop, and the ceiling')
code(r'''
if len(C):
    rows = []
    for ds in ORDER:
        silent = C[(C.data == ds) & (C.model == 'Persistence')].rate_err.mean()
        for m, v in VARS:
            x = C[(C.data == ds) & (C.model == m) & (C.variant == v)]
            if len(x) and m != 'Persistence':
                s = x.groupby('seed')[['gamma', 'rate_err', 'vp_norm']].mean()
                rows.append(dict(data=ds, model=label(m, v), Gamma=pm(s.gamma.mean(), s.gamma.std(ddof=1) if len(s) > 1 else np.nan),
                                 **{'rate error': pm(s.rate_err.mean(), s.rate_err.std(ddof=1) if len(s) > 1 else np.nan, 2),
                                    'Victor Purpura per spike': pm(s.vp_norm.mean(), s.vp_norm.std(ddof=1) if len(s) > 1 else np.nan, 2),
                                    'silent model rate error': f'{silent:.2f}'}))
    save_table(pd.DataFrame(rows), 'table07_closed_loop', 'Closed loop after the warm up on held out traces; a silent model (no spikes) has the rate error in the last column')

if len(CE):
    bins = sorted([c for c in CE.columns if c.startswith('bin')], key=lambda c: int(c[3:]))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    for ax, (pert, gg) in zip(axes, CE.groupby('perturbation')):
        for k, (sz, g) in enumerate(gg.groupby('size')):
            for ds, ls in (('Izhikevich', '-'), ('AdEx', '--')):
                gd = g[g.data == ds]
                if len(gd):
                    y = gd[bins].mean()
                    ax.plot(np.arange(len(bins)) * 20 + 10, y.values, color=[BLUE, ORANGE, RUST][k % 3], ls=ls, marker='o', ms=2, lw=0.9, label=f'{ds}, {sz:g}')
        gm = C[(C.model == 'GRU') & (C.variant == 'roll')].gamma.mean() if len(C) else np.nan
        if np.isfinite(gm):
            ax.axhline(gm, color=NAVY, lw=0.8, ls=':', label='GRU closed loop (rollout tuned)')
        ax.set_title(pert); ax.set_xlabel('Time after the warm up (ms)'); ax.axhline(0, color=GREY, lw=0.5)
    axes[0].set_ylabel('Gamma (1 ms) of the perturbed simulator'); axes[1].legend(fontsize=5.3, loc='upper left', bbox_to_anchor=(1.01, 1))
    save_fig(fig, 'fig05_ceiling_drift')

    g = CE.groupby(['data', 'perturbation', 'size']).gamma.mean().reset_index()
    fig, ax = plt.subplots(figsize=(4.0, 2.4))
    for (ds, pert), gg in g.groupby(['data', 'perturbation']):
        ax.plot(gg['size'], gg.gamma, marker='o', ms=2.5, lw=0.9, ls='-' if ds == 'Izhikevich' else '--',
                color=BLUE if pert.startswith('voltage') else ORANGE, label=f'{ds}, {pert}')
    ax.set_xscale('log'); ax.set_xlabel('Perturbation size'); ax.set_ylabel('Gamma (1 ms), whole scored part')
    ax.set_title('How much timing the true simulator keeps'); ax.legend(fontsize=5.3)
    save_fig(fig, 'fig06_ceiling_size')
''')

code(r'''
# one held out trace, 3 ms ahead: noisy input tuned against rollout tuned GRU
d0 = DATASETS[0]
data0 = T.dataset(dict(kw(d0), cfg=CFG[d0]))
t = sorted(N.held(data0), key=lambda t: -len(t['spikes']))[0]
fig, axes = plt.subplots(2, 1, figsize=(7.0, 2.8), sharex=True, sharey=True)
for ax, tag, v in zip(axes, (f'ft_{d0}_GRU_s0', f'roll_{d0}_GRU_s0'), ('ft', 'roll')):
    if not os.path.exists(f'{RUNS}/{tag}.pt'):
        continue
    net, vs, is_ = N.load('GRU', tag, RUNS, device)
    (idx, p), = F.ahead(net, t['V'], t['I'], vs, is_, device, 30, [30]).values()
    tt = np.arange(len(t['V'])) * S.DT
    ax.plot(tt, t['V'], color=NAVY, lw=0.5); ax.plot(tt[idx], p, color=shade(ORANGE, VSTYLE[v][1]), lw=0.6, ls='--')
    ax.set_title(f"{DN[d0]}, {t['phenotype']} {t['amp']:g}: GRU, {VNAME[v]}, 3 ms ahead", fontsize=6.5); ax.set_ylabel('V (mV)')
axes[-1].set_xlabel('Time (ms)')
save_fig(fig, 'fig07_three_ms_example')
''')

md('## 5. Claims check')
code(r'''
rows = []
def claim(ds, text, res, ok):
    rows.append(dict(data=ds, claim=text, result=res, verdict='supported' if ok else 'not supported'))

for ds in ORDER:
    for h in (20, 30):
        if not len(ST):
            break
        s = ST[(ST.data == ds) & (ST.horizon_ms == ms(h))]
        for comp in ('GRU, rollout tuned vs GRU, noisy input tuned', 'GRU, ensemble, rollout tuned vs GRU, noisy input tuned',
                     'GRU, ensemble, rollout tuned vs Persistence', 'GRU, ensemble, rollout tuned vs ARX'):
            r = s[s.comparison == comp]
            if len(r):
                r = r.iloc[0]
                claim(ds, f'{comp.split(" vs ")[0]} forecasts spikes {ms(h):g} ms ahead better than {comp.split(" vs ")[1]}',
                      f"{r.a:.3f} against {r.b:.3f}, Holm p {r.p_holm:.3g}", r.a > r.b and r.p_holm < 0.05)
    if len(C):
        silent = C[(C.data == ds) & (C.model == 'Persistence')].rate_err.mean()
        g = C[(C.data == ds) & (C.model == 'GRU') & (C.variant.isin(['roll', 'ens_roll']))].groupby('variant').rate_err.mean()
        if len(g):
            claim(ds, 'Rollout tuned GRU (single or ensemble) beats a silent model on closed loop rate error',
                  f'{g.min():.2f} against {silent:.2f}', g.min() < silent)
if len(CE):
    for ds in CE.data.unique():
        g = CE[(CE.data == ds) & (CE.perturbation.str.startswith('voltage')) & (CE['size'] == 0.1)].gamma.mean()
        claim(ds, 'The true simulator keeps spike timing (Gamma >= 0.5) after a 0.1 mV kick', f'{g:.3f}', g >= 0.5)
CL = pd.DataFrame(rows)
save_table(CL, 'table08_claims', 'Faithfulness claims after the improvements (supported means higher and Holm p < 0.05)')
''')

md('## 6. Save everything')
code(r'''
for f in glob.glob(f'{RUNS}/*.lock') + glob.glob(f'{RUNS}/jobs_*.json'):
    os.remove(f)
for f in glob.glob(f'{RUNS}/*'):  # copies of earlier notebooks' runs stay out of the zip
    b = os.path.basename(f)
    if not (b.startswith(('roll_', 'ens_')) or b.startswith('worker')):
        os.remove(f)
CE.to_csv(f'{TABS}/ceiling_raw.csv', index=False)
summary_txt = dict(mode='smoke' if SMOKE else 'full', minutes=round((time.time() - T_START) / 60, 1), datasets=DATASETS,
                   eval_models=EVAL_MODELS, roll_models=ROLL_MODELS, roll_seeds=ROLL_SEEDS, cfg_roll=CFG_ROLL, strides=STRIDE, ceiling=CEIL,
                   figures=len(glob.glob(f'{FIGS}/*.pdf')), tables=len(glob.glob(f'{TABS}/*.csv')))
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
print(sys.argv[1], 'cells', len(cells))
