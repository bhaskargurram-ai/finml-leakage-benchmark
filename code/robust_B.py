# Cost sensitivity and break-even costs for Arena B strategies
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from analyze_B import load, select, portfolio, sr, PPY
RES = sys.argv[1]
R, ex = load(f'{RES}/arenaB_real.pkl')
def strat(key, scheme, fam):
    r = R[key]; cache = {i: portfolio(r['preds'][i], ex['fwd_raw'], ex['ok']) for i in range(len(r['grid']))}
    return select(r, fam, scheme, ex, cache)
S = {'Clean (best)': strat((0, 0, 0), 'ts', 'best'), 'Clean (ridge)': strat((0, 0, 0), 'ts', 'ridge'),
     'ENTITY+TUNE (LightGBM)': strat((0, 1, 0), 'test', 'lgbm'), 'ALIGN (best)': strat((1, 0, 0), 'ts', 'best'),
     'Momentum 12-1': ex['mom'], 'Reversal 5d': -ex['r5']}
rows = []
for nm, p in S.items():
    g, _, to = portfolio(p, ex['fwd_raw'], ex['ok'], cost=0.0)
    row = dict(strategy=nm, turnover=to.mean(), breakeven_bp=1e4 * g.mean() / to.mean())
    for c in [0, 5, 10, 20, 30]: row[f'sr_{c}bp'] = sr(g - c / 1e4 * to)
    rows.append(row)
D = pd.DataFrame(rows); D.to_csv(f'{RES}/robustB_costs.csv', index=False); print(D.round(3).to_string())
