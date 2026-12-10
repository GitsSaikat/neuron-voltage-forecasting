"""Scan M1 NWB files: family, layer, sweep amplitudes, spike counts, quality."""
import sys, os, glob, json, h5py, numpy as np
from scipy.signal import find_peaks
out = []
for fn in sorted(glob.glob(os.path.join(sys.argv[1], '*.nwb'))):
    try:
        f = h5py.File(fn, 'r')
    except Exception as e:
        print('bad', fn, e); continue
    g = f['general/DandiIcephysMetadata']
    meta = {k: (g[k][()].decode() if isinstance(g[k][()], bytes) else float(g[k][()])) for k in g}
    acq, stim = f['acquisition'], f['stimulus/presentation']
    sw = []
    for k in acq:
        n = k[-3:]
        sk = 'CurrentClampStimulusSeries' + n
        if sk not in stim:
            continue
        I = stim[sk]['data'][()]; V = acq[k]['data'][()]
        rate = float(acq[k]['starting_time'].attrs['rate'])
        nz = np.flatnonzero(np.abs(I) > 1e-9)
        if not len(nz):
            continue
        amp = float(np.median(I[nz]))
        seg = V[nz[0]:nz[-1]]
        pk, _ = find_peaks(seg, height=-10, prominence=20, distance=int(rate / 1000))
        base = float(np.median(V[:nz[0]]))
        sw.append(dict(n=n, amp=round(amp, 1), on=int(nz[0]), off=int(nz[-1]), rate=rate, len=len(V), n_spikes=len(pk),
                       base=base, vmax=float(V.max()), vmin=float(V.min())))
    out.append(dict(file=os.path.basename(fn), family=meta.get('RNA_family'), rtype=meta.get('RNA_type'),
                    layer=meta.get('inferred_layer'), conf=meta.get('RNA_type_confidence'), cell=meta.get('cell_id'),
                    cre=f['general/subject/cre'][()].decode() if 'cre' in f['general/subject'] else '', sweeps=sw))
json.dump(out, open(sys.argv[2], 'w'))
