"""Arena C null that keeps volatility clustering (sizes of daily returns in order, signs shuffled).
Usage: python3 code/analyze_C_sign.py results/arenaC_sign results -> results/arenaC_signnull_cells.csv, arenaC_signnull_summary.csv"""
import sys, os, glob, pickle, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import clark_west
IN, OUT = sys.argv[1], sys.argv[2]
def r2(y, f, b): return 100 * (1 - ((y - f) ** 2).sum() / ((y - b) ** 2).sum())
rows = []
for p in sorted(glob.glob(f'{IN}/arenaC_Mkt_signnull*.pkl')):
    D = pickle.load(open(p, 'rb')); y, bm, blk, G = D['y'], D['bm'], D['block'], D['grid']
    for fam in ['lstm', 'ridge']:
        idx = [i for i, g in enumerate(G) if g[0] == fam]
        for key, lab in [((0, 0, 0), 'clean'), ((1, 0, 0), 'DECOMP'), ((0, 1, 1), 'SCALE+SHUF'), ((1, 1, 1), 'DECOMP+SCALE+SHUF')]:
            P, V = D['preds'][key], D['val'][key]; f = np.empty(len(y))
            for b in range(V.shape[1]): m = blk == b; f[m] = P[min(idx, key=lambda i: V[i, b])][m]
            rows.append(dict(seed=D['seed'], fam=fam, label=lab, r2=r2(y, f, bm), hit=100 * np.mean(np.sign(f) == np.sign(y)), cw_p=clark_west(y, f, bm)[1]))
C = pd.DataFrame(rows); C.to_csv(f'{OUT}/arenaC_signnull_cells.csv', index=False); g = C.groupby(['fam', 'label'])
S = pd.DataFrame({'n': g.r2.size(), 'mean_r2': g.r2.mean(), 'min_r2': g.r2.min(), 'max_r2': g.r2.max(), 'frac_pos': g.r2.apply(lambda x: (x > 0).mean()), 'frac_cw': g.cw_p.apply(lambda x: (x < .05).mean()), 'mean_hit': g.hit.mean()}).reset_index()
S.to_csv(f'{OUT}/arenaC_signnull_summary.csv', index=False); print(S.round(2).to_string())
