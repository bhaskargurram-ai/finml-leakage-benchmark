import sys, os, pickle, json, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from analyze_B import load, select, portfolio, ic_series, sr, deflated_sr, pbo_cscv, PPY
from common import shapley
PROC, RES = sys.argv[1], sys.argv[2]; tag = sys.argv[3] if len(sys.argv) > 3 else 'real'
R, ex = load(f'{RES}/arenaB_{tag}.pkl')
d = pd.read_csv(f'{RES}/arenaB_{tag}_cells.csv')
CH4 = ['ENTITY', 'FSEL', 'CVSHUF', 'TUNE']
out = {}
# 4-channel Shapley on the ALIGN=0 slice
for met in ['sr_gross', 'sr_net', 'ic']:
    rows = []
    for fam in ['ridge', 'lgbm', 'best']:
        sub = d[(d.fam == fam) & (d.ALIGN == 0)].set_index(CH4)[met]; vals = {}
        for bits in itertools.product([0, 1], repeat=4): vals[frozenset(i for i, b in enumerate(bits) if b)] = sub.loc[bits]
        phi = shapley(vals, 4); rows.append(dict(fam=fam, clean=vals[frozenset()], all4=vals[frozenset(range(4))], **{f'phi_{c}': v for c, v in zip(CH4, phi)}, **{f'solo_{c}': vals[frozenset([i])] - vals[frozenset()] for i, c in enumerate(CH4)}))
    pd.DataFrame(rows).to_csv(f'{RES}/arenaB_{tag}_shapley4_{met}.csv', index=False); print(met); print(pd.DataFrame(rows).round(3).to_string())
# validation-score inflation: mean validation IC under purged TS vs shuffled CV vs realised OOS IC, per grid point (clean data config)
r0 = R[(0, 0, 0)]; G = r0['grid']; rows = []
for i, g in enumerate(G):
    oos = np.nanmean(ic_series(r0['preds'][i], ex['tgt'], ex['ok']))
    rows.append(dict(model=g[0], params=str(g[1]), val_ts=100 * np.nanmean(r0['val_ts'][i]), val_cv=100 * np.nanmean(r0['val_cv'][i]), oos_ic=100 * oos))
V = pd.DataFrame(rows); V.to_csv(f'{RES}/arenaB_{tag}_valinflation.csv', index=False); print(V.round(2).to_string())
# which grid point does each scheme pick per year
pick = {}
for sch, key in [('ts', 'val_ts'), ('cv', 'val_cv')]:
    pick[sch] = [int(np.argmax([r0[key][i][k] for i in range(len(G))])) for k in range(len(r0['years']))]
cnt = {sch: pd.Series(v).value_counts().to_dict() for sch, v in pick.items()}; print('picks', cnt)
out['picks'] = {k: {str(a): int(b) for a, b in v.items()} for k, v in cnt.items()}
# DSR and PBO on the ALIGN=0 configurations (4 data configs x 7 grid points = 28 trials)
for al, pre in [(0, 'noalign'), (1, 'align')]:
  keys = [k for k in R if k[0] == al]
  M = np.column_stack([portfolio(R[k]['preds'][i], ex['fwd_raw'], ex['ok'])[1] for k in keys for i in range(len(R[k]['grid']))])
  Mg = np.column_stack([portfolio(R[k]['preds'][i], ex['fwd_raw'], ex['ok'])[0] for k in keys for i in range(len(R[k]['grid']))])
  for nm, MM in [('net', M), ('gross', Mg)]:
    srs = MM.mean(0) / MM.std(0, ddof=1); b = np.argmax(srs)
    dsr, sr0 = deflated_sr(MM[:, b], srs, MM.shape[1])
    out[f'{pre}_{nm}'] = dict(n_trials=int(MM.shape[1]), best_sr=float(sr(MM[:, b])), sr0=float(sr0), dsr=float(dsr), pbo=float(pbo_cscv(MM)))
print(json.dumps(out, indent=1)); json.dump(out, open(f'{RES}/arenaB_{tag}_extra.json', 'w'), indent=1)
if tag != 'real': sys.exit()
# regimes: weekly net/gross returns for selected configurations
dates = r0['dates']; vix = pd.read_pickle(f'{PROC}/fred_VIXCLS.pkl').ffill().reindex(dates, method='ffill').values
usrec = pd.read_pickle(f'{PROC}/fred_USREC.pkl'); usrec.index = usrec.index.to_period('M'); rec = usrec.reindex(dates.to_period('M')).fillna(0).values.astype(bool)
hv = vix > np.nanpercentile(vix, 66.7)
sel = {'Clean (best)': ((0, 0, 0), 'ts', 'best'), 'ENTITY+TUNE (LightGBM)': ((0, 1, 0), 'test', 'lgbm'), 'ALIGN (best)': ((1, 0, 0), 'ts', 'best')}
series = {}
for nm, (k, sch, fam) in sel.items():
    r = R[k]; cache = {i: portfolio(r['preds'][i], ex['fwd_raw'], ex['ok']) for i in range(len(r['grid']))}
    p = select(r, fam, sch, ex, cache); g, n, _ = portfolio(p, ex['fwd_raw'], ex['ok']); series[nm] = (g, n)
gm, nm_, _ = portfolio(ex['mom'], ex['fwd_raw'], ex['ok']); series['Momentum 12-1'] = (gm, nm_)
rows = []
for nm, (g, n) in series.items():
    row = dict(strategy=nm, full_gross=sr(g), full_net=sr(n))
    for lab, m in [('recession', rec), ('expansion', ~rec), ('high_vix', hv), ('low_vix', ~hv), ('1991-2007', dates.year <= 2007), ('2008-2026', dates.year >= 2008)]:
        row[lab] = sr(g[m])
    rows.append(row)
T = pd.DataFrame(rows); T.to_csv(f'{RES}/regimeB.csv', index=False); print(T.round(2).to_string())
pickle.dump({'dates': dates, 'series': series, 'vix': vix}, open(f'{RES}/regimeB_series.pkl', 'wb'))
