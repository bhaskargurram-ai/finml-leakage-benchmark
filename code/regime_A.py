import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from analyze_A import load, series
from common import r2_os
PROC, OUT = sys.argv[1], sys.argv[2]
R = load(f'{OUT}/arenaA_real.pkl')
usrec = pd.read_pickle(f'{PROC}/fred_USREC.pkl'); usrec.index = usrec.index.to_period('M')
gw = pd.read_pickle(f'{PROC}/gw_monthly.pkl')
r0 = R[(0, 0, 0, 0)]; r1 = R[(1, 1, 1, 1)]
idx = r0['index']; per = idx.to_period('M')
rec = usrec.reindex(per).values.astype(bool)
svar_lag = gw.svar.shift(1).reindex(idx).values
hv = svar_lag > np.nanpercentile(svar_lag, 66.7)
eras = {'1957-1989': (idx.year <= 1989), '1990-2007': (idx.year >= 1990) & (idx.year <= 2007), '2008-2024': idx.year >= 2008}
cases = {'clean': (r0, 0), 'all_leaks': (r1, 1)}
rows = []
for fam in ['comb', 'ridge', 'lasso', 'pcr', 'rf', 'lgbm', 'best']:
    for cname, (r, tune) in cases.items():
        f, _ = series(r, fam, tune); y, ha = r['y'], r['ha']
        row = dict(fam=fam, case=cname, full=100 * r2_os(y, f, ha))
        for nm, m in [('recession', rec), ('expansion', ~rec), ('high_vol', hv), ('low_vol', ~hv)] + list(eras.items()):
            row[nm] = 100 * r2_os(y[m], f[m], ha[m])
        d = (y - ha) ** 2 - (y - f) ** 2                    # monthly SSE gain
        pos = np.sort(d)[::-1]; top = pos[:int(0.05 * len(d))].sum()
        row['share_gain_top5pct'] = top / max(d.sum(), 1e-12) if d.sum() > 0 else np.nan
        rows.append(row)
df = pd.DataFrame(rows); df.to_csv(f'{OUT}/regimeA.csv', index=False); print(df.round(2).to_string())
# window-start snooping: R2_OS evaluated from start year s to 2024, for clean comb / clean best
starts = list(range(1957, 2006))
ws = {}
for fam, r, tune in [('comb', r0, 0), ('best', r0, 0), ('ridge', r0, 0), ('lgbm', r0, 0), ('pcr', r0, 0)]:
    f, _ = series(r, fam, tune); y, ha = r['y'], r['ha']
    ws[fam] = [100 * r2_os(y[idx.year >= s], f[idx.year >= s], ha[idx.year >= s]) for s in starts]
ws = pd.DataFrame(ws, index=starts); ws.to_csv(f'{OUT}/window_start_A.csv'); print(ws.describe().round(2))
# Giacomini-Rossi fluctuation test (rolling m=120) for clean comb and clean best vs HA
def gr_stat(y, f, b, m):
    d = (y - b) ** 2 - (y - f) ** 2; P = len(d)
    u = d - d.mean(); L = int(np.floor(P ** (1 / 3))); v = np.mean(u * u)
    for l in range(1, L + 1): v += 2 * (1 - l / (L + 1)) * np.mean(u[l:] * u[:-l])
    roll = pd.Series(d).rolling(m).mean().values
    return roll * np.sqrt(m) / np.sqrt(v)
def gr_crit(P, m, reps=4000, seed=0):
    rng = np.random.default_rng(seed); mx = []
    for _ in range(reps):
        e = rng.standard_normal(P); c = np.concatenate([[0], np.cumsum(e)])
        s = (c[m:] - c[:-m]) / np.sqrt(m); mx.append(np.max(np.abs(s)))
    return np.percentile(mx, 95)
gr = {}
for fam in ['comb', 'best', 'pcr']:
    f, _ = series(r0, fam, 0); s = gr_stat(r0['y'], f, r0['ha'], 120); gr[fam] = s
cv = gr_crit(len(r0['y']), 120)
G = pd.DataFrame(gr, index=idx); G.to_csv(f'{OUT}/gr_fluct_A.csv')
json.dump({'gr_cv_two_sided_5pct': cv, 'max_abs': {k: float(np.nanmax(np.abs(v))) for k, v in gr.items()},
           'max': {k: float(np.nanmax(v)) for k, v in gr.items()}, 'min': {k: float(np.nanmin(v)) for k, v in gr.items()}}, open(f'{OUT}/gr_A.json', 'w'), indent=1)
print('GR cv', cv, {k: (np.nanmin(v).round(2), np.nanmax(v).round(2)) for k, v in gr.items()})
