"""Helper used for the December 2026 revision: splice partial reruns into existing result pickles so that only the
affected configurations are recomputed. A full run of arenaA.py produces the same numbers; this only saves compute.
Entries of the fix file with the full model grid replace the stored configuration; a LightGBM-only fix file (run with
unstandardised inputs, scale = 0) is copied into both scale variants of the matching configuration.
Usage: python3 code/splice_cfg.py FIX.pkl TARGET.pkl"""
import sys, pickle, numpy as np
fix = {(r['scale'], r['pub'], r['hp'], r['fsel']): r for r in pickle.load(open(sys.argv[1], 'rb'))}
res = pickle.load(open(sys.argv[2], 'rb')); n = 0
for k, r in enumerate(res):
    key = (r['scale'], r['pub'], r['hp'], r['fsel'])
    if key in fix and fix[key]['grid'] == r['grid']: res[k] = fix[key]; n += 1; continue
    f = fix.get((0, r['pub'], r['hp'], r['fsel']))
    if f is not None and all(g[0] == 'lgbm' for g in f['grid']):
        assert np.allclose(f['y'], r['y']); idx = [i for i, g in enumerate(r['grid']) if g[0] == 'lgbm']; assert [r['grid'][i] for i in idx] == f['grid']
        for j, i in enumerate(idx): r['preds'][i] = f['preds'][j]; r['valmse'][i] = f['valmse'][j]
        n += 1
pickle.dump(res, open(sys.argv[2], 'wb')); print('spliced', n, 'configurations into', sys.argv[2])
