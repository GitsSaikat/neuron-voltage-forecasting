"""Choose 2 cells per RNA family and the sweep amplitudes for each split."""
import json, sys
S = json.load(open(sys.argv[1]))
FAM = ['Pvalb', 'Sst', 'Vip', 'Lamp5', 'Sncg', 'IT', 'PT', 'CT']

def plan(s):
    sw = {x['amp']: x for x in s['sweeps'] if x['amp'] > 0}
    sup = sorted(a for a, x in sw.items() if x['n_spikes'] >= 2)
    if not sup:
        return None
    r0 = sup[0]
    lv = [r0 + 40 * k for k in range(9) if r0 + 40 * k in sw and sw[r0 + 40 * k]['n_spikes'] >= 1]
    sub = [a for a, x in sw.items() if x['n_spikes'] == 0 and a < r0]
    ok = (len(lv) == 9 and sub and all(-85 < sw[a]['base'] < -55 and sw[a]['vmax'] > 0 for a in lv)
          and max(x['base'] for x in s['sweeps']) - min(x['base'] for x in s['sweeps']) < 12)
    if not ok:
        return None
    test = [lv[i] for i in (1, 4, 7)]; val = [lv[2]]
    train = [a for a in lv[:-1] if a not in test + val] + [max(sub)]
    return dict(train=train, val=val, test_interp=test, test_extrap=[lv[-1]])

chosen = []
for fam in FAM:
    c = [s for s in S if s['family'] == fam and (s['conf'] or 0) >= 0.5]
    c = [(s, plan(s)) for s in sorted(c, key=lambda s: -(s['conf'] or 0))]
    c = [(s, p) for s, p in c if p]
    print(fam, 'usable', len(c))
    for s, p in c[:2]:
        chosen.append(dict(file=s['file'], family=fam, rtype=s['rtype'], layer=s['layer'], conf=s['conf'], cell=s['cell'],
                           cre=s['cre'], splits=p, n_spikes={a: x['n_spikes'] for a, x in ((x['amp'], x) for x in s['sweeps'])
                                                              if a in sum(p.values(), [])}))
        print('  ', s['rtype'], s['layer'], s['conf'], p)
json.dump(chosen, open(sys.argv[2], 'w'), indent=1)
print(len(chosen), 'cells')
