"""Matched-window control for Arena C. Usage: python3 code/analyze_C_matched.py results/arenaC results -> results/arenaC_matched.csv
Compares, with all other channels off: causal VMD on the trailing 256 days (clean), two-sided VMD on a centred 256-day window, and VMD on the full series."""
import sys, os, glob, pickle, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import clark_west
IN, OUT = sys.argv[1], sys.argv[2]
def r2(y, f, b): return 100 * (1 - ((y - f) ** 2).sum() / ((y - b) ** 2).sum())
def sel(P, V, blk, idx):
    out = np.empty(P.shape[1])
    for b in range(V.shape[1]): m = blk == b; out[m] = P[min(idx, key=lambda i: V[i, b])][m]
    return out
rows = []
for f in sorted(glob.glob(f'{IN}/arenaC_matched_*.pkl')):
    M = pickle.load(open(f, 'rb')); D = pickle.load(open(f'{IN}/arenaC_{M["series"]}_real.pkl', 'rb')); y, bm, blk, G = D['y'], D['bm'], D['block'], D['grid']
    T = len(y); rng = np.random.default_rng(7); BL = 21; nb = int(np.ceil(T / BL)); IDX = (rng.integers(0, T - BL + 1, size=(2000, nb))[:, :, None] + np.arange(BL)).reshape(2000, -1)[:, :T]
    for fam in ['lstm', 'ridge']:
        idx = [i for i, g in enumerate(G) if g[0] == fam]
        for arm, P, V in [('causal_256', D['preds'][(0, 0, 0)], D['val'][(0, 0, 0)]), ('centred_256', M['preds'], M['val']), ('full_series', D['preds'][(1, 0, 0)], D['val'][(1, 0, 0)])]:
            fc = sel(P, V, blk, idx); bs = 100 * (1 - ((y - fc) ** 2)[IDX].sum(1) / ((y - bm) ** 2)[IDX].sum(1))
            rows.append(dict(series=M['series'], fam=fam, arm=arm, r2=r2(y, fc, bm), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), hit=100 * np.mean(np.sign(fc) == np.sign(y)), cw_p=clark_west(y, fc, bm)[1], n_edge=M['n_edge']))
df = pd.DataFrame(rows); df.to_csv(f'{OUT}/arenaC_matched.csv', index=False); print(df.round(2).to_string())
