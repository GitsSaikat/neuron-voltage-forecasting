"""Builds notebook 3 (faithfulness) as an .ipynb file."""
import json, sys

cells = []
md = lambda s: cells.append(('markdown', s.strip('\n')))
code = lambda s: cells.append(('code', s.strip('\n')))

md('''
# Notebook 3: faithfulness

Two questions. Can the saved engines run in closed loop without the fast 3 to 5 ms oscillation, and how faithful are
the predictions of every model, the baselines included, when they must look further ahead than one sample?

1. Noisy input fine tuning from the saved weights: Gaussian noise on the voltage history, clean next sample target.
   The best noise level and epoch are picked on validation closed loop, and validation one step RMSE may rise by at most 25%.
2. A horizon benchmark that treats every model the same way: each sample is predicted from data that end h samples
   earlier (0.1 to 50 ms), scored by RMSE and by spike coincidence (Gamma, 1 ms window), plus closed loop spike
   train distances (Victor Purpura, van Rossum, ISI distribution, rate).
3. The same on the Allen recordings, then significance tests and a claims check.

How to run on Kaggle: GPU on (T4 x2 or P100), Internet off. Attach the outputs of notebook 1 (required) and
notebook 2 plus the `spike-eswa-allen` dataset (for the Allen part). Nothing is retrained from scratch.
Run once with `SMOKE = True`, then set `SMOKE = False` and use Save Version, Save & Run All.
Everything lands in `/kaggle/working/nb3`, and the last cell zips it.
''')

code(r'''
SMOKE = True  # False for the full run

import os, sys, glob, json, time, shutil, platform, warnings
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
from IPython.display import display, FileLink
warnings.filterwarnings('ignore')
T_START = time.time()

KAGGLE = os.path.exists('/kaggle/working')
WORK = '/kaggle/working' if KAGGLE else os.path.abspath('work')
INPUT = '/kaggle/input' if KAGGLE else os.path.abspath('input')
OUT = os.path.join(WORK, 'nb3_smoke' if SMOKE else 'nb3')
RUNS, FIGS, TABS = (os.path.join(OUT, d) for d in ('runs', 'figures', 'tables'))
for d in (RUNS, FIGS, TABS):
    os.makedirs(d, exist_ok=True)
os.chdir(WORK)

n_gpus = torch.cuda.device_count()
device = 'cuda' if n_gpus else 'cpu'
print('python', platform.python_version(), '| torch', torch.__version__, '| numpy', np.__version__, '| pandas', pd.__version__)
print('gpus:', [torch.cuda.get_device_name(i) for i in range(n_gpus)] or 'none, using cpu')
print('mode:', 'smoke' if SMOKE else 'full', '| output:', OUT)

def bring(pattern):
    n = 0
    for f in sorted(glob.glob(pattern, recursive=True)):
        if os.path.basename(f).startswith('jobs_'):
            continue
        stem = f[:-5]
        for ext in ('.json', '.pt'):
            dst = os.path.join(RUNS, os.path.basename(stem) + ext)
            if os.path.exists(stem + ext) and not os.path.exists(dst):
                shutil.copy(stem + ext, dst)
        n += 1
    return n

# required: notebook 1 output (synthetic models with weights)
n1 = bring(f'{INPUT}/**/nb1/runs/synth_*.json')
assert n1, 'attach the output of notebook 1 (folder nb1/runs with synth_*.json and .pt files)'
print('synthetic runs from notebook 1:', n1)
# optional: notebook 2 output (Allen models) and the Allen sweeps
n2 = bring(f'{INPUT}/**/nb2/runs/allen_*.json')
hits = sorted(glob.glob(f'{INPUT}/**/allen_sweeps.npz', recursive=True))
ALLEN = os.path.dirname(hits[0]) if hits else None
HAVE_ALLEN = bool(n2) and ALLEN is not None and os.path.exists(f'{ALLEN}/allen_meta.json')
print('Allen runs from notebook 2:', n2, '| Allen sweeps:', ALLEN or 'not attached', '| Allen part:', 'on' if HAVE_ALLEN else 'off')
# an earlier version of this notebook can be attached to resume
print('finished runs from an earlier version:', bring(f'{INPUT}/**/nb3/runs/*.json'))
''')

md('Shared code, written to files so background workers can import it.')
code('%%writefile spikelab.py\n' + open('spikelab.py').read())
code('%%writefile nb3_tasks.py\n' + open('nb3_tasks.py').read())

code(r'''
import importlib
sys.path.insert(0, WORK)
import spikelab as S, nb3_tasks as T
importlib.reload(S); importlib.reload(T)
from scipy.stats import wilcoxon, friedmanchisquare, rankdata
SCRIPT, TASKS = os.path.abspath('spikelab.py'), os.path.abspath('nb3_tasks.py')

MODELS, SEEDS = list(S.MODELS), [0, 1, 2, 3, 4]
CFG_FT = dict(sigmas=[0.5, 1.0, 2.0], epochs=4, lr=3e-4, bs=64, stride=2, one_step_slack=0.25)
CFG_FT_A = dict(CFG_FT, stride=4, bs=128, crop=[500, 7000])
CFG_HZ = dict(stride=2)
CFG_HZ_A = dict(stride=4, crop=[500, 7000])
PER_GPU = 2
if SMOKE:
    MODELS, SEEDS = ['GRU'], [0]
    CFG_FT.update(sigmas=[1.0], epochs=1, stride=25)
    CFG_FT_A.update(sigmas=[1.0], epochs=1, stride=40, crop=[500, 2500])
    CFG_HZ.update(max_traces=6)
    CFG_HZ_A.update(crop=[500, 2500], max_traces=6)
print('models', MODELS, '| seeds', SEEDS); print('fine tune', CFG_FT); print('fine tune Allen', CFG_FT_A)

NAVY, BLUE, ORANGE, RUST, GREY, LIGHT, SKY, PURPLE, GREEN = '#2C3E50', '#2E86C1', '#E67E22', '#A04000', '#95A5A6', '#F4F6F7', '#5DADE2', '#7D3C98', '#1E8449'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7,
                     'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.3, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left', 'axes.edgecolor': NAVY, 'axes.labelcolor': NAVY,
                     'xtick.color': NAVY, 'ytick.color': NAVY, 'text.color': NAVY, 'legend.frameon': False})
COL = {'LSTM': BLUE, 'GRU': ORANGE, 'RNN': GREEN, 'StabRNN': PURPLE, 'TCN': RUST, 'MLP': SKY, 'ARX': GREY, 'Persistence': '#BFC9CA'}
MARK = {'LSTM': 'o', 'GRU': 's', 'RNN': '^', 'StabRNN': 'v', 'TCN': 'D', 'MLP': 'P', 'ARX': 'x', 'Persistence': '+'}
name = lambda m: S.NAMES.get(m, m)
lab = lambda m, v: name(m) if v in ('', 'base') or m in ('ARX', 'Persistence') else f'{name(m)}, tuned'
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


def pm(m, s, d=2):
    if not np.isfinite(m):
        return ''
    return f'{m:.{d}f} ± {s:.{d}f}' if np.isfinite(s) else f'{m:.{d}f}'


def per_seed(df, col, by):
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
    d = (np.asarray(a, float) - np.asarray(b, float))
    d = d[np.isfinite(d)]
    if len(d) < 6 or np.allclose(d, 0):
        return np.nan, np.nan, len(d)
    nz = d[d != 0]
    rk = rankdata(np.abs(nz))
    return float(wilcoxon(d).pvalue), float((rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum()), len(d)


def load_json(tag):
    f = f'{RUNS}/{tag}.json'
    return json.load(open(f)) if os.path.exists(f) else None


def load_net(tag, m):
    net = S.make_model(m)[0]
    net.load_state_dict(torch.load(f'{RUNS}/{tag}.pt', map_location=device))
    return net.to(device).eval()


def job(task, tag, **kw):
    return dict(task=task, tag=tag, tasks=TASKS, **kw)

print('helpers ready')
''')

md('## 1. Noisy input fine tuning from the saved weights')
code(r'''
DATASETS = [('synth', dict(data='synth', cfg=CFG_FT))]
if HAVE_ALLEN:
    DATASETS.append(('allen', dict(data='allen', allen_dir=ALLEN, cfg=CFG_FT_A)))
jobs = []
for d, kw in DATASETS:
    for m in MODELS:
        for s in SEEDS:
            if os.path.exists(f'{RUNS}/{d}_{m}_s{s}.pt'):
                jobs.append(job('finetune', f'ft_{d}_{m}_s{s}', model=m, seed=s, base=f'{d}_{m}_s{s}', **kw))
jobs.sort(key=lambda j: j['data'] != 'allen')  # longest first
print(len(jobs), 'fine tuning jobs')
S.launch(jobs, RUNS, SCRIPT, n_gpus, PER_GPU)
''')

md('## 2. Horizon benchmark: every model through the same code')
code(r'''
hjobs = []
for d, kw in DATASETS:
    base_kw = dict(data=d, cfg=CFG_HZ if d == 'synth' else CFG_HZ_A, **({'allen_dir': ALLEN} if d == 'allen' else {}))
    for m in MODELS:
        for s in SEEDS:
            for v, run in (('base', f'{d}_{m}_s{s}'), ('ft', f'ft_{d}_{m}_s{s}')):
                if os.path.exists(f'{RUNS}/{run}.pt'):
                    hjobs.append(job('horizon', f'hz_{d}_{v}_{m}_s{s}', model=m, seed=s, variant=v, run=run, **base_kw))
    for m in ('ARX', 'Persistence'):
        hjobs.append(job('horizon', f'hz_{d}_base_{m}', model=m, seed=0, variant='base', **base_kw))
hjobs.sort(key=lambda j: j['data'] != 'allen')
print(len(hjobs), 'horizon jobs')
S.launch(hjobs, RUNS, SCRIPT, n_gpus, PER_GPU)

def load_hz(d):
    H, C = [], []
    for f in sorted(glob.glob(f'{RUNS}/hz_{d}_*.json')):
        r = json.load(open(f)); j = r['job']
        key = dict(model=j['model'], variant=j['variant'], seed=j['seed'])
        H += [dict(key, **x) for x in r['horizon']]
        C += [dict(key, **x) for x in r['closed_loop']]
    H, C = pd.DataFrame(H), pd.DataFrame(C)
    for df in (H, C):
        if len(df):
            df['label'] = [lab(m, v) for m, v in zip(df.model, df.variant)]
    return H, C

HS, CS = load_hz('synth')
HA, CA = load_hz('allen') if HAVE_ALLEN else (pd.DataFrame(), pd.DataFrame())
print('synthetic horizon rows', len(HS), '| Allen horizon rows', len(HA))
''')

code(r'''
FT = {d: [r for r in (load_json(f'ft_{d}_{m}_s{s}') for m in MODELS for s in SEEDS) if r] for d, _ in DATASETS}
rows = []
for d, runs in FT.items():
    for m in MODELS:
        rs = [r for r in runs if r['job']['model'] == m]
        if not rs:
            continue
        sig = pd.Series([r['best_sigma'] for r in rs]).value_counts().to_dict()
        rows.append(dict(data='simulated' if d == 'synth' else 'Allen', model=name(m), runs=len(rs),
                         **{'noise kept (mV: runs)': '; '.join(f'{k:g}: {v}' for k, v in sorted(sig.items())),
                            'epoch kept': pm(np.mean([r['best_epoch'] for r in rs]), np.std([r['best_epoch'] for r in rs], ddof=1) if len(rs) > 1 else np.nan, 1),
                            'validation score, base': pm(np.mean([r['base_score'] for r in rs]), np.std([r['base_score'] for r in rs], ddof=1) if len(rs) > 1 else np.nan),
                            'validation score, tuned': pm(np.mean([r['best_score'] for r in rs]), np.std([r['best_score'] for r in rs], ddof=1) if len(rs) > 1 else np.nan)}))
save_table(pd.DataFrame(rows), 'table01_finetune_choice',
           'Noisy input fine tuning: noise level and epoch kept on validation (score = closed loop rate error + van Rossum per spike; 0 for noise means the base model was kept)')

hist = pd.DataFrame([dict(data=d, model=r['job']['model'], seed=r['job']['seed'], **h) for d, runs in FT.items() for r in runs for h in r['history']])
if len(hist):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for ax, col, yl in zip(axes, ('rate_err', 'val_rmse'), ('Closed loop rate error (validation)', 'One step RMSE, validation (mV)')):
        g = hist[(hist.data == 'synth') & (hist.model == 'GRU')]
        for k, (sig, gg) in enumerate(g[g.sigma > 0].groupby('sigma')):
            c = [BLUE, ORANGE, RUST, PURPLE][k % 4]
            base = g[g.sigma == 0].groupby('seed')[col].first()
            curve = pd.concat([base.rename(0)], axis=1)
            for ep, ge in gg.groupby('epoch'):
                curve[ep] = ge.set_index('seed')[col]
            ax.plot(curve.columns, curve.mean(0), color=c, marker='o', ms=2.5, lw=0.9, label=f'{sig:g} mV')
            ax.fill_between(curve.columns, curve.min(0), curve.max(0), color=c, alpha=0.15, lw=0)
        ax.set_xlabel('Epoch (0 = saved weights)'); ax.set_ylabel(yl)
    axes[0].set_yscale('log'); axes[0].legend(title='input noise', fontsize=5.5, title_fontsize=6)
    axes[0].set_title('GRU, simulated data: fine tuning against validation')
    save_fig(fig, 'fig01_finetune_curves')
''')

md('## 3. Closed loop before and after fine tuning (simulated, held out currents)')
code(r'''
CLM = [('gamma', 'Gamma', 3, 'higher'), ('rate_err', 'rate error', 2, 'lower'), ('isi_w1', 'ISI distance (ms)', 2, 'lower'),
       ('vp_norm', 'Victor Purpura per spike', 2, 'lower'), ('vr', 'van Rossum', 2, 'lower'), ('rmse', 'RMSE (mV)', 2, 'lower')]

def cl_table(C):
    rows = []
    for m in MODELS + ['ARX', 'Persistence']:
        for v in ('base', 'ft'):
            d = C[(C.model == m) & (C.variant == v)]
            if not len(d):
                continue
            row = dict(model=lab(m, v))
            for col, nm, dd, _ in CLM:
                g = per_seed(d, col, ('model',)).iloc[0]
                row[nm] = pm(g['mean'], g['std'], dd)
            rows.append(row)
    return pd.DataFrame(rows)

def cl_stats(C, unit=('phenotype', 'amp')):
    rows = []
    for m in MODELS:
        for col, nm, _, better in CLM[:5]:
            piv = C[C.model == m].groupby(['variant', *unit])[col].mean().unstack(0)
            if 'base' not in piv or 'ft' not in piv:
                continue
            p, r, n = paired(piv['ft'], piv['base'])
            rows.append(dict(model=name(m), metric=nm, n=n, base=float(piv['base'].mean()), tuned=float(piv['ft'].mean()),
                             p=p, r_rb=r, better=better))
    t = pd.DataFrame(rows)
    if len(t):
        t['p_holm'] = holm(t['p'].fillna(1.0))
    return t

save_table(cl_table(CS), 'table02_closed_loop_before_after',
           'Closed loop on held out simulated currents, after the warm up, before and after fine tuning (mean ± SD over seeds)')
st = cl_stats(CS)
save_table(st.round(4), 'table03_closed_loop_stats',
           'Fine tuned against saved weights, closed loop: Wilcoxon signed rank on per trace values averaged over seeds, Holm corrected over all rows')
''')

code(r'''
data_s = S.synthetic_dataset()
t_ms = np.arange(len(data_s['train'][0]['V'])) * S.DT
show = [m for m in ('GRU', 'LSTM', 'StabRNN') if m in MODELS]
ex = [t for t in data_s['test_interp'] if t['amp'] == 11 and t['phenotype'] in ('RS', 'IB', 'FS', 'LTS')]
fig, axes = plt.subplots(len(ex), 2 * len(show), figsize=(7.0, 1.0 * len(ex) + 0.6), sharex=True, sharey=True, squeeze=False)
for j, m in enumerate(show):
    for k, v in enumerate(('base', 'ft')):
        tag = f'synth_{m}_s0' if v == 'base' else f'ft_synth_{m}_s0'
        if not os.path.exists(f'{RUNS}/{tag}.pt'):
            continue
        run = load_json(tag)
        roll = S.rollout(load_net(tag, m), ex, S.Scaler(**run['scaler_v']), S.Scaler(**run['scaler_i']), device)
        for i, t in enumerate(ex):
            ax = axes[i, 2 * j + k]
            ax.axvspan(0, S.WARM_MS, color=shade(GREY, 0.75), lw=0)
            ax.plot(t_ms, t['V'], color=NAVY, lw=0.5)
            ax.plot(t_ms, roll[i], color=COL[m] if v == 'ft' else shade(COL[m], 0.45), lw=0.5)
            if i == 0:
                ax.set_title(f"{name(m).replace('Stabilized RNN', 'Stab. RNN')}\n{'tuned' if v == 'ft' else 'saved'}", fontsize=6.0, loc='center')
            if 2 * j + k == 0:
                ax.set_ylabel(t['phenotype'], rotation=0, ha='right', va='center', fontweight='bold')
for ax in axes[-1]:
    ax.set_xlabel('Time (ms)')
fig.legend([Patch(color=shade(GREY, 0.75)), plt.Line2D([], [], color=NAVY, lw=0.8), plt.Line2D([], [], color=ORANGE, lw=0.8)],
           ['warm up (true V)', 'simulator', 'closed loop'], ncol=3, loc='lower center', bbox_to_anchor=(0.5, -0.02), fontsize=6)
fig.subplots_adjust(bottom=0.14, wspace=0.08, hspace=0.15)
save_fig(fig, 'fig02_closed_loop_before_after')

CL_S = (S.STEP[0] + S.STEP[1] - S.WARM_MS) / 1000
m0 = 'GRU' if 'GRU' in MODELS else MODELS[0]
fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.6), sharex=True)
axes = axes.ravel()
allcl = []
for v in ('base', 'ft'):
    for s in SEEDS:
        r = load_json(f'synth_{m0}_s{s}' if v == 'base' else f'ft_synth_{m0}_s{s}')
        if r:
            allcl += [dict(x, variant=v, seed=s) for x in r['closed_loop']]
allcl = pd.DataFrame(allcl)
for k, p in enumerate(S.PHENOTYPES):
    ax = axes[k]
    if not len(allcl):
        break
    d = allcl[allcl.phenotype == p]
    tr = d.groupby('amp')['n_true'].first() / CL_S
    ax.plot(tr.index, tr.values, color=NAVY, lw=1.4, label='simulator')
    for v, c, ls in (('base', shade(COL[m0], 0.45), '--'), ('ft', COL[m0], '-')):
        dv = d[d.variant == v]
        g = (dv.n_pred / CL_S).groupby([dv.amp, dv.seed]).mean().groupby('amp')  # seed means per current
        ax.fill_between(g.min().index, g.min().values, g.max().values, color=c, alpha=0.2, lw=0)
        ax.plot(g.mean().index, g.mean().values, color=c, ls=ls, marker='o', ms=2, lw=0.8,
                label=f"{name(m0)}, {'tuned' if v == 'ft' else 'saved'} (band: min to max over seeds)")
    ax.set_title(p); ax.set_yscale('symlog', linthresh=10); ax.set_ylim(bottom=0)
    if k % 4 == 0:
        ax.set_ylabel('Rate (Hz)')
    if k >= 3:
        ax.set_xlabel('Step current I')
axes[3].tick_params(labelbottom=True)
axes[-1].axis('off')
h, l = axes[0].get_legend_handles_labels()
axes[-1].legend(h, l, loc='center', fontsize=6)
save_fig(fig, 'fig03_rate_vs_current_before_after')
''')

code(r'''
# ISI distributions in closed loop, all held out currents, seed 0
fig, axes = plt.subplots(1, 7, figsize=(7.0, 2.2), sharey=True)
nets = {}
for v in ('base', 'ft'):
    tag = f'synth_{m0}_s0' if v == 'base' else f'ft_synth_{m0}_s0'
    if os.path.exists(f'{RUNS}/{tag}.pt'):
        r = load_json(tag)
        nets[v] = (load_net(tag, m0), S.Scaler(**r['scaler_v']), S.Scaler(**r['scaler_i']))
tests = [t for s in S.TESTS for t in data_s[s]]
W = S.warm_steps(tests)
rolls = {v: S.rollout(n, tests, a, b, device) for v, (n, a, b) in nets.items()}
for ax, p in zip(axes, S.PHENOTYPES):
    sets = [('simulator', [np.diff(S.detect_spikes(t['V'][W:])) for t in tests if t['phenotype'] == p], NAVY)]
    for v, rr in rolls.items():
        sets.append((f"{'tuned' if v == 'ft' else 'saved'}", [np.diff(S.detect_spikes(x[W:])) for x, t in zip(rr, tests) if t['phenotype'] == p],
                     COL[m0] if v == 'ft' else shade(COL[m0], 0.45)))
    for k, (nm, isi, c) in enumerate(sets):
        x = np.concatenate(isi) if isi else np.zeros(0)
        if len(x):
            parts = ax.violinplot(np.log10(x), positions=[k], widths=0.8, showextrema=False)
            for b in parts['bodies']:
                b.set_facecolor(c); b.set_alpha(0.75); b.set_edgecolor('none')
    ax.set_xticks(range(len(sets))); ax.set_xticklabels([s[0] for s in sets], rotation=60, fontsize=5.5)
    ax.set_title(p)
axes[0].set_ylabel('ISI (ms)')
axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f'{10 ** y:g}'))
fig.suptitle(f'Closed loop interspike intervals on held out currents ({name(m0)}, seed 0)', fontsize=7.5, color=NAVY, x=0.01, ha='left')
save_fig(fig, 'fig04_isi_distributions')

rows = []
for d, runs in FT.items():
    for m in MODELS:
        b = [load_json(f'{d}_{m}_s{s}') for s in SEEDS]
        t = [r for r in runs if r['job']['model'] == m]
        def heldrmse(rs):
            vals = [np.mean([x['rmse'] for x in r['one_step'] if x['split'] in S.TESTS]) for r in rs if r]
            return pm(np.mean(vals), np.std(vals, ddof=1) if len(vals) > 1 else np.nan) if vals else ''
        if t:
            rows.append(dict(data='simulated' if d == 'synth' else 'Allen', model=name(m), **{'one step RMSE, saved (mV)': heldrmse(b),
                             'one step RMSE, tuned (mV)': heldrmse(t)}))
save_table(pd.DataFrame(rows), 'table04_one_step_cost', 'Cost of fine tuning for one step accuracy on held out data (mean ± SD over seeds)')
''')

md('## 4. Horizon benchmark on simulated data')
code(r'''
HZ_MODELS = [(m, v) for m in MODELS for v in ('base', 'ft')] + [('ARX', 'base'), ('Persistence', 'base')]

def hz_table(H, col, hs, d=2):
    rows = []
    for m, v in HZ_MODELS:
        x = H[(H.model == m) & (H.variant == v)]
        if not len(x):
            continue
        row = dict(model=lab(m, v))
        for h in hs:
            xx = x[x.h == h]
            if len(xx) and xx[col].notna().any():
                g = per_seed(xx, col, ('model',)).iloc[0]
                row[f'{ms(h):g} ms'] = pm(g['mean'], g['std'], d)
        rows.append(row)
    return pd.DataFrame(rows)

def hz_stats(H, col, hs, ref, unit=('phenotype', 'amp')):
    rows = []
    for h in hs:
        x = H[H.h == h]
        piv = x.groupby(['label', *unit])[col].mean().unstack(0)
        if ref not in piv:
            continue
        cols = [c for c in piv if piv[c].notna().all()]
        if len(cols) >= 3:
            fr = friedmanchisquare(*[piv[c] for c in cols])
            rows.append(dict(horizon_ms=ms(h), comparison=f'Friedman over {len(cols)} models', n=len(piv), p=float(fr.pvalue),
                             stat=f'chi2 = {fr.statistic:.1f}'))
        for o in piv:
            if o == ref:
                continue
            p, r, n = paired(piv[ref], piv[o])
            rows.append(dict(horizon_ms=ms(h), comparison=f'{ref} vs {o}', n=n, median_diff=float(np.nanmedian(piv[ref] - piv[o])), p=p, r_rb=r))
    t = pd.DataFrame(rows)
    if len(t):
        t['p_holm'] = holm(t['p'].fillna(1.0))
    return t

ALLH = T.HORIZONS + T.LONG
if len(HS):
    save_table(hz_table(HS, 'rmse', ALLH), 'table05_horizon_rmse',
               'RMSE (mV) of the h ahead prediction on held out simulated currents; every model runs on its own output for h samples, current known')
    save_table(hz_table(HS, 'gamma_1ms', T.HORIZONS, 3), 'table06_horizon_gamma',
               'Spike coincidence Gamma (1 ms window) of the h ahead trace on held out simulated currents; 1 perfect, 0 chance')
    save_table(hz_table(HS, 'jitter', T.HORIZONS, 3), 'table07_horizon_jitter',
               'Spike timing error (ms) of matched spikes in the h ahead trace (2 ms matching window)')
    REF = lab(m0, 'ft') if (HS.variant == 'ft').any() else lab(m0, 'base')
    st = hz_stats(HS, 'gamma_1ms', [10, 30, 50], REF)
    st2 = hz_stats(HS, 'rmse', [1, 10, 30], REF)
    st = pd.concat([st.assign(metric='Gamma, 1 ms'), st2.assign(metric='RMSE')], ignore_index=True)
    st['p_holm'] = holm(st['p'].fillna(1.0))
    save_table(st.round(5), 'table08_horizon_stats',
               f'Horizon benchmark, {REF} against every other model: Wilcoxon on per trace values averaged over seeds, Holm corrected over all rows')
''')

code(r'''
def hz_plot(H, col, hs, ax, logy=False, models=None):
    for m, v in (models or HZ_MODELS):
        x = H[(H.model == m) & (H.variant == v) & H.h.isin(hs)]
        if not len(x) or x[col].isna().all():
            continue
        g = x.groupby(['h', 'seed'])[col].mean().groupby('h').agg(['mean', 'std'])
        ls = ':' if m == 'Persistence' else '--' if m == 'ARX' or v == 'base' and m in MODELS else '-'
        c = COL[m] if v == 'ft' or m in ('ARX', 'Persistence') else shade(COL[m], 0.45)
        ax.errorbar(ms(g.index.values), g['mean'], yerr=g['std'].fillna(0), color=c, ls=ls, marker=MARK[m], ms=2.5, lw=0.9,
                    capsize=0, label=lab(m, v))
    ax.set_xscale('log'); ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%g'))
    if logy:
        ax.set_yscale('log')
    ax.set_xlabel('Horizon (ms)')

key = [(m0, 'base'), (m0, 'ft'), ('LSTM', 'ft'), ('TCN', 'base'), ('MLP', 'base'), ('ARX', 'base'), ('Persistence', 'base')]
key = [k for k in key if k[0] in MODELS + ['ARX', 'Persistence']]
if len(HS):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    hz_plot(HS, 'rmse', ALLH, axes[0], True, key); axes[0].set_ylabel('RMSE (mV)'); axes[0].set_title('Error against horizon')
    hz_plot(HS, 'gamma_1ms', T.HORIZONS, axes[1], False, key); axes[1].set_ylabel('Gamma, 1 ms window'); axes[1].set_title('Spike timing against horizon')
    axes[1].axhline(0, color=GREY, lw=0.5)
    axes[1].legend(fontsize=5.5, loc='upper left', bbox_to_anchor=(1.01, 1))
    save_fig(fig, 'fig05_horizon_curves')

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    for ax, col, nm in zip(axes, ('gamma', 'gamma_1ms', 'gamma_05ms'), ('2 ms', '1 ms', '0.5 ms')):
        hz_plot(HS, col, T.HORIZONS, ax, False, [(m, 'ft') for m in MODELS] + [('ARX', 'base'), ('Persistence', 'base')])
        ax.set_title(f'Gamma, {nm} window'); ax.axhline(0, color=GREY, lw=0.5)
    axes[0].set_ylabel('Gamma'); axes[-1].legend(fontsize=5.3, loc='upper left', bbox_to_anchor=(1.01, 1))
    save_fig(fig, 'fig06_horizon_gamma_windows')

    # how far ahead each model keeps Gamma (1 ms) at or above 0.5
    rows = []
    for m, v in HZ_MODELS:
        x = HS[(HS.model == m) & (HS.variant == v) & HS.h.isin(T.HORIZONS)]
        if not len(x):
            continue
        for s, xs in x.groupby('seed'):
            g = xs.groupby('h').gamma_1ms.mean()
            okh = [h for h in sorted(g.index) if g[h] >= 0.5]
            reach = 0.0
            for h in sorted(g.index):
                if g[h] >= 0.5:
                    reach = ms(h)
                else:
                    break
            rows.append(dict(label=lab(m, v), model=m, seed=s, reach=reach))
    RE = pd.DataFrame(rows)
    order = RE.groupby('label').reach.mean().sort_values().index
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    for i, l in enumerate(order):
        x = RE[RE.label == l]
        ax.barh(i, x.reach.mean(), color=COL[x.model.iloc[0]] if 'tuned' in l or x.model.iloc[0] in ('ARX', 'Persistence') else shade(COL[x.model.iloc[0]], 0.45))
        ax.scatter(x.reach, np.full(len(x), i), s=6, color=NAVY, zorder=3)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
    ax.set_xlabel('Furthest horizon with Gamma (1 ms) >= 0.5 (ms)'); ax.set_title('Spike forecast reach, simulated')
    save_fig(fig, 'fig07_spike_forecast_reach')
    save_table(RE.groupby('label').reach.agg(['mean', 'std']).round(2).reset_index().rename(columns={'label': 'model', 'mean': 'reach ms', 'std': 'SD'}),
               'table09_spike_forecast_reach', 'Furthest horizon at which the h ahead trace keeps Gamma (1 ms) >= 0.5, per seed, simulated held out currents')
''')

code(r'''
# one held out trace, predicted 3 ms ahead by each model
H3 = 30
t = [x for x in data_s['test_interp'] if x['phenotype'] == 'RS' and x['amp'] == 11][0]
fig, axes = plt.subplots(4, 1, figsize=(7.0, 4.4), sharex=True, sharey=True)
cands = [(m0, 'ft', f'ft_synth_{m0}_s0'), (m0, 'base', f'synth_{m0}_s0'), ('ARX', 'base', None), ('Persistence', 'base', None)]
for ax, (m, v, tag) in zip(axes, cands):
    if tag and not os.path.exists(f'{RUNS}/{tag}.pt'):
        continue
    if tag:
        r = load_json(tag); net = load_net(tag, m); vs_, is__ = S.Scaler(**r['scaler_v']), S.Scaler(**r['scaler_i'])
    else:
        vs_, is__ = S.fit_scalers(data_s['train'])
        net = (S.Persistence() if m == 'Persistence' else S.ARX(*S.windows(data_s['train'], vs_, is__, 2))).to(device).eval()
    idx, p = T.ahead(net, t['V'], t['I'], vs_, is__, device, H3, [H3])[H3]
    ax.plot(t_ms, t['V'], color=NAVY, lw=0.6)
    ax.plot(t_ms[idx], p, color=COL[m] if v == 'ft' or not tag else shade(COL[m], 0.45), lw=0.6, ls='--')
    ax.set_title(f'{lab(m, v)}, {ms(H3):g} ms ahead', fontsize=6.5)
    ax.set_ylabel('V (mV)')
axes[-1].set_xlabel('Time (ms)')
save_fig(fig, 'fig08_three_ms_ahead_example')
''')

md('## 5. The same on the Allen recordings')
code(r'''
if HAVE_ALLEN and len(HA):
    save_table(cl_table(CA), 'table10_allen_closed_loop_before_after',
               'Closed loop on held out Allen sweeps after the warm up, before and after fine tuning (mean ± SD over seeds)')
    sta = cl_stats(CA)
    save_table(sta.round(4), 'table11_allen_closed_loop_stats', 'Allen, fine tuned against saved weights in closed loop: Wilcoxon on per sweep values, Holm corrected')
    save_table(hz_table(HA, 'rmse', ALLH), 'table12_allen_horizon_rmse', 'RMSE (mV) of the h ahead prediction on held out Allen sweeps')
    save_table(hz_table(HA, 'gamma_1ms', T.HORIZONS, 3), 'table13_allen_horizon_gamma', 'Gamma (1 ms window) of the h ahead trace on held out Allen sweeps')
    REF_A = lab(m0, 'ft') if (HA.variant == 'ft').any() else lab(m0, 'base')
    sa = pd.concat([hz_stats(HA, 'gamma_1ms', [10, 30, 50], REF_A).assign(metric='Gamma, 1 ms'),
                    hz_stats(HA, 'rmse', [1, 10, 30], REF_A).assign(metric='RMSE')], ignore_index=True)
    sa['p_holm'] = holm(sa['p'].fillna(1.0))
    save_table(sa.round(5), 'table14_allen_horizon_stats', f'Allen horizon benchmark, {REF_A} against every other model, Wilcoxon, Holm corrected')

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    hz_plot(HA, 'rmse', ALLH, axes[0], True, key); axes[0].set_ylabel('RMSE (mV)'); axes[0].set_title('Allen: error against horizon')
    hz_plot(HA, 'gamma_1ms', T.HORIZONS, axes[1], False, key); axes[1].set_ylabel('Gamma, 1 ms window'); axes[1].set_title('Allen: spike timing against horizon')
    axes[1].axhline(0, color=GREY, lw=0.5); axes[1].legend(fontsize=5.5, loc='upper left', bbox_to_anchor=(1.01, 1))
    save_fig(fig, 'fig09_allen_horizon_curves')

    data_a = S.allen_dataset(ALLEN, tuple(CFG_FT_A['crop']))
    cells = ['Rorb 1', 'Rbp4 1', 'Pvalb 1', 'Sst 1']
    pick = []
    for c in cells:
        tr = sorted([t for t in data_a['test_interp'] if t['phenotype'] == c], key=lambda t: t['amp'])
        if tr:
            pick.append(tr[len(tr) // 2])
    if pick:
        WA = S.warm_steps(pick); on = 500
        fig, axes = plt.subplots(len(pick), 2, figsize=(7.0, 1.2 * len(pick) + 0.5), sharex=True, squeeze=False)
        for k, v in enumerate(('base', 'ft')):
            tag = f'allen_{m0}_s0' if v == 'base' else f'ft_allen_{m0}_s0'
            if not os.path.exists(f'{RUNS}/{tag}.pt'):
                continue
            r = load_json(tag)
            roll = S.rollout(load_net(tag, m0), pick, S.Scaler(**r['scaler_v']), S.Scaler(**r['scaler_i']), device)
            for i, t in enumerate(pick):
                ax = axes[i, k]
                tt = (np.arange(len(t['V'])) - on) * S.DT
                ax.axvspan(tt[0], tt[WA], color=shade(GREY, 0.75), lw=0)
                ax.plot(tt, t['V'], color=NAVY, lw=0.4)
                ax.plot(tt, roll[i], color=COL[m0] if v == 'ft' else shade(COL[m0], 0.45), lw=0.4)
                if k == 0:
                    ax.set_ylabel(f"{t['phenotype']}\n{t['amp']} pA", rotation=0, ha='right', va='center')
                if i == 0:
                    ax.set_title(f"{name(m0)}, {'tuned' if v == 'ft' else 'saved'}: closed loop on held out sweeps")
        for ax in axes[-1]:
            ax.set_xlabel('Time from onset (ms)')
        save_fig(fig, 'fig10_allen_closed_loop_before_after')
else:
    print('Allen part skipped: attach the notebook 2 output and the spike-eswa-allen dataset')
''')

md('## 6. Paired view and claims check')
code(r'''
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
for ax, (col, nm) in zip(axes, (('rate_err', 'Closed loop rate error'), ('vp_norm', 'Victor Purpura per spike'), ('isi_w1', 'ISI distance (ms)'))):
    for i, m in enumerate(MODELS):
        g = CS[CS.model == m].groupby(['variant', 'seed'])[col].mean().unstack(0)
        if 'base' not in g or 'ft' not in g:
            continue
        for s, r in g.iterrows():
            ax.plot([i - 0.15, i + 0.15], [r['base'], r['ft']], color=COL[m], lw=0.6, marker='o', ms=2)
    for m, ls in (('ARX', '--'), ('Persistence', ':')):
        x = CS[CS.model == m][col].mean()
        if np.isfinite(x):
            ax.axhline(x, color=GREY, ls=ls, lw=0.7, label=name(m))
    ax.set_xticks(range(len(MODELS))); ax.set_xticklabels([name(m) for m in MODELS], rotation=40, ha='right')
    ax.set_title(nm); ax.set_yscale('log')
axes[0].set_ylabel('saved (left) to tuned (right), one line per seed')
axes[-1].legend(fontsize=5.5)
save_fig(fig, 'fig11_paired_before_after')

def mean_of(C, m, v, col):
    x = C[(C.model == m) & (C.variant == v)][col]
    return float(x.mean()) if len(x) else np.nan

rows = []
for nm_d, C, H in (('simulated', CS, HS), ('Allen', CA, HA)):
    if not len(C):
        continue
    b, f = mean_of(C, m0, 'base', 'rate_err'), mean_of(C, m0, 'ft', 'rate_err')
    silent = mean_of(C, 'Persistence', 'base', 'vp_norm')
    vpb, vpf = mean_of(C, m0, 'base', 'vp_norm'), mean_of(C, m0, 'ft', 'vp_norm')
    gb, gf = mean_of(C, m0, 'base', 'gamma'), mean_of(C, m0, 'ft', 'gamma')
    rows.append(dict(data=nm_d, claim=f'Fine tuning reduces closed loop rate error of {name(m0)}', result=f'{b:.2f} to {f:.2f}',
                     verdict='supported' if f < b else 'not supported'))
    rows.append(dict(data=nm_d, claim=f'Tuned {name(m0)} spike trains are closer to the truth than a silent baseline (Victor Purpura per spike below 1)',
                     result=f'tuned {vpf:.2f}, saved {vpb:.2f}, silent baseline {silent:.2f}', verdict='supported' if vpf < silent else 'not supported'))
    rows.append(dict(data=nm_d, claim=f'Tuned {name(m0)} reproduces closed loop spike timing (Gamma >= 0.5)', result=f'saved {gb:.3f}, tuned {gf:.3f}',
                     verdict='supported' if gf >= 0.5 else 'not supported'))
    if len(H):
        for h in (10, 30, 50):
            g = {k: H[(H.label == k) & (H.h == h)].gamma_1ms.mean() for k in H.label.unique()}
            best_base = max((g.get(name(x), np.nan) for x in ('ARX', 'Persistence')), key=lambda z: z if np.isfinite(z) else -9)
            mine = g.get(lab(m0, 'ft'), g.get(name(m0), np.nan))
            rows.append(dict(data=nm_d, claim=f'{name(m0)} forecasts spikes {ms(h):g} ms ahead better than ARX and persistence (Gamma, 1 ms)',
                             result=f'{mine:.3f} against best baseline {best_base:.3f}', verdict='supported' if mine > best_base else 'not supported'))
        r1 = {k: H[(H.label == k) & (H.h == 1)].rmse.mean() for k in H.label.unique()}
        r30 = {k: H[(H.label == k) & (H.h == 30)].rmse.mean() for k in H.label.unique()}
        mine1, mine30 = r1.get(lab(m0, 'ft'), np.nan), r30.get(lab(m0, 'ft'), np.nan)
        rows.append(dict(data=nm_d, claim=f'{name(m0)} has lower RMSE than ARX 3 ms ahead', result=f"{mine30:.2f} against ARX {r30.get('ARX', np.nan):.2f} mV",
                         verdict='supported' if mine30 < r30.get('ARX', np.inf) else 'not supported (a misplaced spike costs twice in RMSE)'))
CLAIMS = pd.DataFrame(rows)
save_table(CLAIMS, 'table15_claims', 'Faithfulness claims checked against these runs (means over seeds and held out traces)')
''')

md('## 7. Save everything')
code(r'''
for f in glob.glob(f'{RUNS}/*.lock') + glob.glob(f'{RUNS}/jobs_*.json'):
    os.remove(f)
summary_txt = dict(mode='smoke' if SMOKE else 'full', minutes=round((time.time() - T_START) / 60, 1), models=MODELS, seeds=SEEDS,
                   allen=HAVE_ALLEN, cfg_ft=CFG_FT, cfg_ft_allen=CFG_FT_A, horizons=T.HORIZONS, long=T.LONG,
                   figures=len(glob.glob(f'{FIGS}/*.pdf')), tables=len(glob.glob(f'{TABS}/*.csv')))
json.dump(summary_txt, open(f'{OUT}/summary.json', 'w'), indent=1)
# base runs copied from notebooks 1 and 2 are left out of the zip to keep it small
keep = set(glob.glob(f'{RUNS}/ft_*') + glob.glob(f'{RUNS}/hz_*') + glob.glob(f'{RUNS}/worker*.log'))
for f in glob.glob(f'{RUNS}/*'):
    if f not in keep:
        os.remove(f)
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
